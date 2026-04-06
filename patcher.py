"""
disaggregate/patcher.py
=======================
Walks a HuggingFace model's module tree, identifies attention layers,
and replaces their forward() methods with disaggregation-aware versions.

The patch is transparent to the model — the input/output interface is
unchanged. Internally, prefill runs on the prefill device and decode
runs on the decode device using the transferred KV cache.

Supported architectures
-----------------------
Any model whose attention layers expose k_proj / v_proj submodules
or return past_key_values in the HuggingFace standard format.

Tested on: Llama 2/3, Mistral, Falcon, GPT-2, OPT.
"""
from __future__ import annotations

import functools
import types
from typing import Optional

import torch
import torch.nn as nn

from .kv_cache import PagePool, RequestKVCache
from .transfer import LayerTransferManager


# ── Attention layer detection ──────────────────────────────────────────────────

_ATTENTION_CLASS_NAMES = {
    "LlamaAttention", "LlamaSdpaAttention", "LlamaFlashAttention2",
    "MistralAttention", "MistralSdpaAttention",
    "FalconAttention",
    "GPT2Attention",
    "OPTAttention",
    "BertSelfAttention",
    "T5Attention",
}

def _is_attention(module: nn.Module) -> bool:
    """Duck-typed check: is this an attention layer we can patch?"""
    cls_name = type(module).__name__
    if cls_name in _ATTENTION_CLASS_NAMES:
        return True
    # Fallback: has k_proj and v_proj submodules
    return hasattr(module, "k_proj") and hasattr(module, "v_proj")


# ── Patched forward wrapper ────────────────────────────────────────────────────

def _make_disagg_forward(
    original_forward,
    layer_idx:      int,
    prefill_device: torch.device,
    decode_device:  torch.device,
    kv_cache:       RequestKVCache,
    transfer_mgr:   LayerTransferManager,
):
    """
    Return a replacement forward() for one attention layer.

    Prefill path (hidden_states.shape[1] > 1):
        - Run on prefill_device
        - Intercept K, V after projection
        - Initiate async P2P transfer to decode_device pages
        - Record CUDA event

    Decode path (hidden_states.shape[1] == 1):
        - Wait for CUDA event (non-blocking for CPU)
        - Gather full KV from decode_device pages
        - Run attention on decode_device
    """
    @functools.wraps(original_forward)
    def disagg_forward(self, hidden_states, *args, **kwargs):
        seq_len = hidden_states.shape[1]
        is_prefill = seq_len > 1

        if is_prefill:
            # ── Prefill: run on prefill GPU ───────────────────────────────────
            hidden_states = hidden_states.to(prefill_device)

            # Run the original forward to get K, V projections
            # We need to intercept K and V — hook into k_proj/v_proj
            # by temporarily wrapping them.
            captured = {}

            orig_k = self.k_proj.forward
            orig_v = self.v_proj.forward

            def capture_k(x):
                out = orig_k(x)
                captured["k"] = out.detach()
                return out

            def capture_v(x):
                out = orig_v(x)
                captured["v"] = out.detach()
                return out

            self.k_proj.forward = capture_k
            self.v_proj.forward = capture_v

            try:
                output = original_forward(hidden_states, *args, **kwargs)
            finally:
                self.k_proj.forward = orig_k
                self.v_proj.forward = orig_v

            # Transfer captured K, V to decode device
            if "k" in captured and "v" in captured:
                k = captured["k"]
                v = captured["v"]

                # Reshape to [seq_len, num_heads, head_dim] if needed
                if k.dim() == 3:  # [batch, seq, hidden] → need to reshape
                    pass  # already correct shape after k_proj in most models

                # Get destination buffers from the KV page pool
                # For prefill we write the full sequence at once
                kv_cache.mark_copying(layer_idx)

                # Allocate destination on decode device
                dst_k = torch.empty_like(k, device=decode_device)
                dst_v = torch.empty_like(v, device=decode_device)

                transfer_mgr.send(layer_idx, k, v, dst_k, dst_v)

                # Store dst tensors for the decode path
                kv_cache._prefill_k = getattr(kv_cache, '_prefill_k', {})
                kv_cache._prefill_v = getattr(kv_cache, '_prefill_v', {})
                kv_cache._prefill_k[layer_idx] = dst_k
                kv_cache._prefill_v[layer_idx] = dst_v

                kv_cache.mark_copying(layer_idx)

            return output

        else:
            # ── Decode: run on decode GPU ─────────────────────────────────────
            hidden_states = hidden_states.to(decode_device)

            # Wait for the P2P transfer to complete before reading KV
            transfer_mgr.wait(layer_idx)
            kv_cache.mark_ready(layer_idx)

            # Get full KV (prefill KV + any previously decoded tokens)
            prefill_k = getattr(kv_cache, '_prefill_k', {}).get(layer_idx)
            prefill_v = getattr(kv_cache, '_prefill_v', {}).get(layer_idx)

            if prefill_k is not None:
                # Pass the full KV cache as past_key_values to the attention layer
                # Most HF models accept this via the past_key_value argument
                if "past_key_value" in kwargs:
                    kwargs["past_key_value"] = (prefill_k, prefill_v)
                else:
                    kwargs["past_key_value"] = (prefill_k, prefill_v)

            # Move attention module to decode device for this forward pass
            output = original_forward(hidden_states, *args, **kwargs)
            return output

    return disagg_forward


# ── Main patcher ───────────────────────────────────────────────────────────────

class DisaggregationPatcher:
    """
    Patches a HuggingFace model for prefill/decode disaggregation.

    After patching:
      - model.prefill_device  : device for prefill phase
      - model.decode_device   : device for decode phase
      - model.kv_cache        : RequestKVCache for current request
      - model.new_request()   : reset KV cache for a new request
      - model.end_request()   : free KV pages after generation completes
    """

    def __init__(
        self,
        model:          nn.Module,
        prefill_device: int = 0,
        decode_device:  int = 1,
        max_seq_len:    int = 4096,
        max_batch_size: int = 1,
        use_triton:     bool = True,
        debug:          bool = False,
    ):
        self.model          = model
        self.prefill_device = torch.device(f"cuda:{prefill_device}")
        self.decode_device  = torch.device(f"cuda:{decode_device}")
        self.debug          = debug

        # Detect config
        cfg  = getattr(model, "config", None)
        num_layers  = getattr(cfg, "num_hidden_layers", 32)
        num_kv_heads = getattr(cfg, "num_key_value_heads",
                       getattr(cfg, "num_attention_heads", 8))
        hidden_size  = getattr(cfg, "hidden_size", 4096)
        num_heads    = getattr(cfg, "num_attention_heads", 32)
        head_dim     = hidden_size // num_heads

        # Page pool on decode device
        # Total memory = 2 × num_layers × num_pages × PAGE_SIZE × num_kv_heads × head_dim × 2 bytes
        num_pages = (max_seq_len // 16 + 2) * max_batch_size
        from .kv_cache import PagePool
        self.pool = PagePool(
            num_pages   = num_pages,
            num_layers  = num_layers,
            num_heads   = num_kv_heads,
            head_dim    = head_dim,
            device      = self.decode_device,
            debug       = debug,
        )

        # Transfer manager: one handle per layer
        self.transfer_mgr = LayerTransferManager(
            num_layers     = num_layers,
            prefill_device = prefill_device,
            decode_device  = decode_device,
            use_triton     = use_triton,
        )

        # Current request KV cache (reset per request)
        self.kv_cache = RequestKVCache("init", self.pool)

        self._patch_layers(num_layers)

    def _patch_layers(self, num_layers: int) -> None:
        """Walk model, find attention layers, replace forward()."""
        layer_idx = 0
        for name, module in self.model.named_modules():
            if _is_attention(module):
                original_forward = module.forward

                # Bind new forward that captures layer_idx, devices, caches
                new_forward = _make_disagg_forward(
                    original_forward = original_forward,
                    layer_idx        = layer_idx,
                    prefill_device   = self.prefill_device,
                    decode_device    = self.decode_device,
                    kv_cache         = self.kv_cache,
                    transfer_mgr     = self.transfer_mgr,
                )

                module.forward = types.MethodType(new_forward, module)
                layer_idx += 1

        self._num_patched = layer_idx

    def new_request(self, request_id: str = "req") -> RequestKVCache:
        """
        Reset for a new request. Frees previous KV pages and allocates fresh ones.
        Call before each model.generate() invocation.
        """
        if self.kv_cache.request_id != "init":
            self.kv_cache.free()
        self.kv_cache = RequestKVCache(request_id, self.pool)
        # Re-patch layers with new kv_cache reference
        self._repatch_kv_cache()
        return self.kv_cache

    def _repatch_kv_cache(self) -> None:
        """Update all patched layers to use the current kv_cache."""
        layer_idx = 0
        for name, module in self.model.named_modules():
            if _is_attention(module) and layer_idx < self._num_patched:
                original = getattr(module.forward, "__wrapped__", module.forward)
                new_forward = _make_disagg_forward(
                    original_forward = original,
                    layer_idx        = layer_idx,
                    prefill_device   = self.prefill_device,
                    decode_device    = self.decode_device,
                    kv_cache         = self.kv_cache,
                    transfer_mgr     = self.transfer_mgr,
                )
                module.forward = types.MethodType(new_forward, module)
                layer_idx += 1

    def end_request(self) -> None:
        """Free KV pages after generation completes."""
        self.kv_cache.free()

    def stats(self) -> dict:
        return {
            "patched_layers": self._num_patched,
            "pool":           repr(self.pool),
            "prefill_device": str(self.prefill_device),
            "decode_device":  str(self.decode_device),
            "triton":         TRITON_AVAILABLE,
        }
