"""
disaggregate
============
Prefill/decode disaggregation for HuggingFace LLMs.

Splits prefill (compute-bound) and decode (memory-bound) phases across
two GPUs, connected via async P2P KV cache transfer with CUDA event
synchronization.

Quick start
-----------
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from disaggregate import disaggregate

    model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")

    # One line — wraps the model, no other changes needed
    patcher = disaggregate(model, prefill_device=0, decode_device=1)

    inputs = tokenizer("Hello, world!", return_tensors="pt")
    patcher.new_request("req_001")
    output = model.generate(**inputs, max_new_tokens=100)
    patcher.end_request()

    print(tokenizer.decode(output[0]))
"""

from .patcher import DisaggregationPatcher
from .kv_cache import PagePool, RequestKVCache, TransferState
from .transfer import KVTransferHandle, LayerTransferManager
from .hardware import check_p2p, enable_p2p, device_info, validate_devices

try:
    from .transfer import TRITON_AVAILABLE
except ImportError:
    TRITON_AVAILABLE = False


def disaggregate(
    model,
    prefill_device: int = 0,
    decode_device:  int = 1,
    max_seq_len:    int = 4096,
    max_batch_size: int = 1,
    use_triton:     bool = True,
    debug:          bool = False,
) -> DisaggregationPatcher:
    """
    Wrap a HuggingFace model for prefill/decode disaggregation.

    Parameters
    ----------
    model           : any HuggingFace CausalLM model
    prefill_device  : GPU index for prefill phase (compute-bound)
    decode_device   : GPU index for decode phase (memory-bound)
    max_seq_len     : maximum sequence length (determines page pool size)
    max_batch_size  : maximum concurrent requests
    use_triton      : use Triton pack/unpack kernels for KV transfer
    debug           : poison unused pages with NaN to catch bugs

    Returns
    -------
    DisaggregationPatcher with .new_request() / .end_request() lifecycle methods.
    """
    if not _cuda_available():
        raise RuntimeError(
            "disaggregate requires CUDA. "
            "No CUDA devices found."
        )

    validate_devices(prefill_device, decode_device)

    p2p = check_p2p(prefill_device, decode_device)
    if p2p:
        enable_p2p(prefill_device, decode_device)
        print(f"[disaggregate] P2P access enabled: GPU {prefill_device} ↔ GPU {decode_device}")
    else:
        print(
            f"[disaggregate] P2P not available between GPU {prefill_device} "
            f"and GPU {decode_device}. Falling back to host-staged transfer."
        )

    patcher = DisaggregationPatcher(
        model          = model,
        prefill_device = prefill_device,
        decode_device  = decode_device,
        max_seq_len    = max_seq_len,
        max_batch_size = max_batch_size,
        use_triton     = use_triton,
        debug          = debug,
    )

    stats = patcher.stats()
    print(
        f"[disaggregate] Patched {stats['patched_layers']} attention layers. "
        f"KV pool: {stats['pool']}. "
        f"Triton: {'enabled' if stats['triton'] else 'disabled (fallback)'}."
    )

    return patcher


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.device_count() >= 2
    except ImportError:
        return False


__all__ = [
    "disaggregate",
    "DisaggregationPatcher",
    "PagePool",
    "RequestKVCache",
    "TransferState",
    "KVTransferHandle",
    "LayerTransferManager",
    "check_p2p",
    "enable_p2p",
    "device_info",
    "validate_devices",
    "TRITON_AVAILABLE",
]
