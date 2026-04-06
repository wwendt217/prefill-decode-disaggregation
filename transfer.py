"""
disaggregate/transfer.py
========================
Async P2P KV cache transfer from prefill GPU → decode GPU.

Synchronization
---------------
cudaMemcpyAsync (via tensor.to(non_blocking=True)) returns immediately.
We use torch.cuda.Event to mark when the copy is complete.
The decode stream must call event.wait() before reading the KV data.

If you get this wrong: decode reads stale or partially-written data.
No error is thrown — output is silently wrong. The state machine in
RequestKVCache prevents this by tracking TransferState per layer.

Triton kernels
--------------
pack_kv_kernel and unpack_kv_kernel are Triton kernels that pack K and V
into a contiguous buffer for efficient P2P transfer, then unpack on the
decode side. This avoids two separate transfers per layer and improves
bus utilization.

Fallback
--------
If Triton is not available, we fall back to tensor.to() directly.
"""
from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


# ── Triton pack/unpack kernels ─────────────────────────────────────────────────

if TRITON_AVAILABLE:

    @triton.jit
    def pack_kv_kernel(
        k_ptr, v_ptr,
        out_ptr,
        total_elems: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """
        Pack K and V tensors into a contiguous output buffer.
        Layout: [K_flat | V_flat]

        This runs on the PREFILL GPU before P2P transfer.
        Contiguous layout improves PCIe/NVLink bus utilization.
        """
        pid     = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        mask    = offsets < total_elems

        # Pack K into first half
        k_vals = tl.load(k_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, k_vals, mask=mask)

        # Pack V into second half
        v_vals = tl.load(v_ptr + offsets, mask=mask)
        tl.store(out_ptr + total_elems + offsets, v_vals, mask=mask)

    @triton.jit
    def unpack_kv_kernel(
        in_ptr,
        k_ptr, v_ptr,
        total_elems: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """
        Unpack a contiguous buffer back into separate K and V tensors.

        This runs on the DECODE GPU after P2P transfer completes.
        """
        pid     = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        mask    = offsets < total_elems

        # Unpack K from first half
        k_vals = tl.load(in_ptr + offsets, mask=mask)
        tl.store(k_ptr + offsets, k_vals, mask=mask)

        # Unpack V from second half
        v_vals = tl.load(in_ptr + total_elems + offsets, mask=mask)
        tl.store(v_ptr + offsets, v_vals, mask=mask)


# ── Transfer handle ────────────────────────────────────────────────────────────

class KVTransferHandle:
    """
    Manages async P2P transfer of one layer's K and V from prefill → decode GPU.

    Usage (called once per layer during prefill):
        handle = KVTransferHandle(prefill_device, decode_device)
        handle.send(k, v, dst_k, dst_v)   # starts async copy, records event
        # ... other work can happen here on both GPUs ...
        handle.wait()                       # decode stream waits for event
        # now safe to read dst_k, dst_v on decode GPU
    """

    def __init__(
        self,
        prefill_device: int,
        decode_device:  int,
        use_triton:     bool = True,
    ):
        self.prefill_device = prefill_device
        self.decode_device  = decode_device
        self.use_triton     = use_triton and TRITON_AVAILABLE

        # CUDA event used to signal transfer completion
        # enable_timing=False for lower overhead
        with torch.cuda.device(prefill_device):
            self._event = torch.cuda.Event(enable_timing=False)

        # Staging buffer on prefill device for packed [K|V] layout
        self._pack_buf: Optional[torch.Tensor] = None

    def send(
        self,
        k: torch.Tensor,   # K on prefill device: [seq_len, num_heads, head_dim]
        v: torch.Tensor,   # V on prefill device: [seq_len, num_heads, head_dim]
        dst_k: torch.Tensor,  # pre-allocated K buffer on decode device
        dst_v: torch.Tensor,  # pre-allocated V buffer on decode device
    ) -> None:
        """
        Initiate async P2P copy.

        1. (Optional) Pack K and V into a contiguous buffer via Triton kernel
        2. Launch cudaMemcpyAsync (via non_blocking=True)
        3. Record CUDA event into the prefill stream

        Returns immediately — copy is in flight.
        """
        with torch.cuda.device(self.prefill_device):
            total_elems = k.numel()

            if self.use_triton:
                # Pack K||V contiguously for a single, cache-efficient P2P copy
                if self._pack_buf is None or self._pack_buf.numel() < total_elems * 2:
                    self._pack_buf = torch.empty(
                        total_elems * 2,
                        device=k.device,
                        dtype=k.dtype,
                    )

                BLOCK = 1024
                grid  = ((total_elems + BLOCK - 1) // BLOCK,)
                pack_kv_kernel[grid](
                    k.contiguous().view(-1),
                    v.contiguous().view(-1),
                    self._pack_buf,
                    total_elems,
                    BLOCK,
                )

                # Single P2P copy: packed buffer → decode device staging
                packed_on_decode = self._pack_buf.to(
                    device=f"cuda:{self.decode_device}",
                    non_blocking=True,
                )

                # Unpack on decode device
                with torch.cuda.device(self.decode_device):
                    BLOCK_D = 1024
                    grid_d  = ((total_elems + BLOCK_D - 1) // BLOCK_D,)
                    unpack_kv_kernel[grid_d](
                        packed_on_decode,
                        dst_k.view(-1),
                        dst_v.view(-1),
                        total_elems,
                        BLOCK_D,
                    )
            else:
                # Fallback: two separate async copies
                dst_k.copy_(k, non_blocking=True)
                dst_v.copy_(v, non_blocking=True)

            # Record event AFTER the copies are enqueued.
            # Event fires only when all preceding work in this stream is done.
            self._event.record(torch.cuda.current_stream(self.prefill_device))

    def wait(self) -> None:
        """
        Make the decode stream wait for the transfer event.

        This does NOT block the CPU. Only the decode GPU stream is held —
        any work already enqueued on the decode stream runs freely.
        Only work enqueued AFTER this call must wait.
        """
        decode_stream = torch.cuda.current_stream(self.decode_device)
        decode_stream.wait_event(self._event)

    def synchronize(self) -> None:
        """Block the CPU until the transfer is complete. Use only in testing."""
        self._event.synchronize()


# ── Layer transfer manager ─────────────────────────────────────────────────────

class LayerTransferManager:
    """
    Manages one KVTransferHandle per transformer layer.
    Provides the send/wait interface used by the disaggregation patcher.
    """

    def __init__(
        self,
        num_layers:     int,
        prefill_device: int,
        decode_device:  int,
        use_triton:     bool = True,
    ):
        self.handles = [
            KVTransferHandle(prefill_device, decode_device, use_triton)
            for _ in range(num_layers)
        ]

    def send(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        dst_k: torch.Tensor,
        dst_v: torch.Tensor,
    ) -> None:
        self.handles[layer_idx].send(k, v, dst_k, dst_v)

    def wait(self, layer_idx: int) -> None:
        self.handles[layer_idx].wait()

    def synchronize_all(self) -> None:
        """Block CPU until all layer transfers complete. Use for debugging."""
        for handle in self.handles:
            handle.synchronize()
