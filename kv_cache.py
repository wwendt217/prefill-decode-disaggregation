"""
disaggregate/kv_cache.py
========================
Paged KV cache memory management for the decode GPU.

Design
------
Memory is pre-allocated at init time in fixed-size PAGES (default 16 tokens).
Requests borrow pages from a free pool; pages are returned when the request
completes. No allocation happens during inference.

This mirrors PagedAttention (vLLM) but simplified for two-GPU disaggregation:
  - Physical pages live on the decode device
  - The prefill GPU writes into decode-device pages via async P2P copy
  - gather_kv() assembles a contiguous view for the attention kernel

State machine (per page)
------------------------
  FREE → IN_USE → FREE

State machine (per transfer)
-----------------------------
  EMPTY → COPYING → READY → CONSUMED
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import torch


# ── Constants ─────────────────────────────────────────────────────────────────

PAGE_SIZE = 16        # tokens per physical page
_NAN = float("nan")   # used to poison buffers in debug mode


# ── Transfer state ─────────────────────────────────────────────────────────────

class TransferState(IntEnum):
    EMPTY    = 0   # no data yet
    COPYING  = 1   # P2P copy in flight
    READY    = 2   # copy complete, safe to read
    CONSUMED = 3   # attention has read this layer's KV


# ── Physical page ──────────────────────────────────────────────────────────────

@dataclass
class KVPage:
    """
    One physical page: holds PAGE_SIZE tokens of K and V
    for one transformer layer on the decode device.
    """
    k:       torch.Tensor    # [PAGE_SIZE, num_heads, head_dim]
    v:       torch.Tensor    # [PAGE_SIZE, num_heads, head_dim]
    fill:    int = 0         # tokens currently written
    in_use:  bool = False


# ── Page pool ──────────────────────────────────────────────────────────────────

class PagePool:
    """
    Pre-allocated pool of KVPage objects on the decode device.

    All memory is reserved at __init__. allocate_page() / free_page()
    are O(1) list operations — no CUDA allocations during inference.

    Parameters
    ----------
    num_pages   : total physical pages in the pool
    num_layers  : transformer layers (one KVPage per layer per logical page)
    num_heads   : number of KV heads
    head_dim    : dimension per head
    device      : decode device
    dtype       : storage dtype (default float16)
    debug       : if True, poison free pages with NaN to catch use-after-free
    """

    def __init__(
        self,
        num_pages: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
        debug: bool = False,
    ):
        self.num_pages  = num_pages
        self.num_layers = num_layers
        self.num_heads  = num_heads
        self.head_dim   = head_dim
        self.device     = device
        self.dtype      = dtype
        self.debug      = debug
        self._lock      = threading.Lock()

        # Pre-allocate all pages
        self._pages: list[list[KVPage]] = [
            [
                KVPage(
                    k=torch.empty(PAGE_SIZE, num_heads, head_dim,
                                  device=device, dtype=dtype),
                    v=torch.empty(PAGE_SIZE, num_heads, head_dim,
                                  device=device, dtype=dtype),
                )
                for _ in range(num_layers)
            ]
            for _ in range(num_pages)
        ]

        if debug:
            for page_row in self._pages:
                for page in page_row:
                    page.k.fill_(_NAN)
                    page.v.fill_(_NAN)

        self._free: list[int] = list(range(num_pages))

    # ── Allocation ────────────────────────────────────────────────────────────

    def allocate(self) -> int:
        """
        Return a free physical page index. O(1).
        Raises RuntimeError if the pool is exhausted.
        """
        with self._lock:
            if not self._free:
                raise RuntimeError(
                    f"KV page pool exhausted ({self.num_pages} pages × "
                    f"{PAGE_SIZE} tokens = {self.num_pages * PAGE_SIZE} slots). "
                    f"Reduce batch size or increase num_pages."
                )
            idx = self._free.pop()
            for layer_idx in range(self.num_layers):
                p = self._pages[idx][layer_idx]
                p.in_use = True
                p.fill   = 0
            return idx

    def free(self, page_idx: int) -> None:
        """Return a page to the pool. O(1)."""
        with self._lock:
            for layer_idx in range(self.num_layers):
                p = self._pages[page_idx][layer_idx]
                p.in_use = False
                p.fill   = 0
                if self.debug:
                    p.k.fill_(_NAN)
                    p.v.fill_(_NAN)
            self._free.append(page_idx)

    def get(self, page_idx: int, layer_idx: int) -> KVPage:
        return self._pages[page_idx][layer_idx]

    # ── Diagnostics ───────────────────────────────────────────────────────────

    @property
    def free_count(self) -> int:
        with self._lock:
            return len(self._free)

    @property
    def used_count(self) -> int:
        return self.num_pages - self.free_count

    @property
    def bytes_allocated(self) -> int:
        """Total GPU memory reserved by this pool."""
        return (
            2               # K and V
            * self.num_pages
            * self.num_layers
            * PAGE_SIZE
            * self.num_heads
            * self.head_dim
            * torch.finfo(self.dtype).bits // 8
        )

    def __repr__(self) -> str:
        return (
            f"PagePool(pages={self.num_pages}, layers={self.num_layers}, "
            f"used={self.used_count}, "
            f"mem={self.bytes_allocated / 1e9:.2f} GB, "
            f"device={self.device})"
        )


# ── Per-request logical KV cache ───────────────────────────────────────────────

class RequestKVCache:
    """
    Logical KV cache for one request, backed by physical pages from a PagePool.

    The page table maps logical page numbers to physical page indices.
    Pages are allocated lazily as tokens arrive and freed on completion.

    Transfer state per layer tracks whether the P2P copy from the prefill GPU
    has completed — the decode attention kernel must not read until READY.
    """

    def __init__(self, request_id: str, pool: PagePool):
        self.request_id   = request_id
        self.pool         = pool
        self.page_table:  list[int] = []           # logical → physical idx
        self.position:    int = 0                  # total tokens written
        self._layer_state: list[TransferState] = [
            TransferState.EMPTY for _ in range(pool.num_layers)
        ]
        self._allocate_page()

    # ── Page management ───────────────────────────────────────────────────────

    def _allocate_page(self) -> None:
        self.page_table.append(self.pool.allocate())

    # ── Writing KV tokens ─────────────────────────────────────────────────────

    def write_token(
        self,
        layer_idx: int,
        k: torch.Tensor,   # [1, num_heads, head_dim]
        v: torch.Tensor,
    ) -> None:
        """
        Write one token's K and V into the correct page slot.
        Allocates a new page if the current one is full.
        Called on the decode device after P2P transfer.
        """
        slot_in_page = self.position % PAGE_SIZE
        if slot_in_page == 0 and self.position > 0:
            self._allocate_page()

        logical_page = self.position // PAGE_SIZE
        phys_idx     = self.page_table[logical_page]
        page         = self.pool.get(phys_idx, layer_idx)

        page.k[slot_in_page] = k.squeeze(0)
        page.v[slot_in_page] = v.squeeze(0)
        page.fill = slot_in_page + 1

    def advance_position(self) -> None:
        """Advance token counter once per full-sequence write (called after all layers)."""
        self.position += 1

    # ── Reading KV for attention ──────────────────────────────────────────────

    def gather_kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Gather all valid K and V tensors for this layer across pages.
        Returns contiguous tensors: [seq_len, num_heads, head_dim].

        In a production system this gather is a custom CUDA kernel.
        Here we use torch.cat for clarity.
        """
        state = self._layer_state[layer_idx]
        if state == TransferState.EMPTY:
            raise RuntimeError(
                f"Request {self.request_id} layer {layer_idx}: "
                f"gather_kv() called before any data was written."
            )
        if state == TransferState.COPYING:
            raise RuntimeError(
                f"Request {self.request_id} layer {layer_idx}: "
                f"gather_kv() called while P2P transfer still in flight. "
                f"Call wait_for_transfer() first."
            )

        chunks_k, chunks_v = [], []
        for logical_page, phys_idx in enumerate(self.page_table):
            page = self.pool.get(phys_idx, layer_idx)
            if page.fill > 0:
                chunks_k.append(page.k[:page.fill])
                chunks_v.append(page.v[:page.fill])

        if not chunks_k:
            raise RuntimeError(
                f"Request {self.request_id} layer {layer_idx}: no KV data found."
            )

        self._layer_state[layer_idx] = TransferState.CONSUMED
        return torch.cat(chunks_k, dim=0), torch.cat(chunks_v, dim=0)

    # ── Transfer state ────────────────────────────────────────────────────────

    def mark_copying(self, layer_idx: int) -> None:
        self._layer_state[layer_idx] = TransferState.COPYING

    def mark_ready(self, layer_idx: int) -> None:
        self._layer_state[layer_idx] = TransferState.READY

    def is_ready(self, layer_idx: int) -> bool:
        return self._layer_state[layer_idx] == TransferState.READY

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def free(self) -> None:
        """Return all pages to the pool. Call when generation completes."""
        for phys_idx in self.page_table:
            self.pool.free(phys_idx)
        self.page_table.clear()
        self.position = 0
        self._layer_state = [TransferState.EMPTY] * self.pool.num_layers

    def __repr__(self) -> str:
        return (
            f"RequestKVCache(id={self.request_id!r}, "
            f"pos={self.position}, pages={len(self.page_table)})"
        )
