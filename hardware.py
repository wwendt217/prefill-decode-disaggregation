"""
disaggregate/hardware.py
========================
GPU capability detection and device pair validation.
"""
from __future__ import annotations

import torch


def check_p2p(src: int, dst: int) -> bool:
    """Return True if direct GPU-to-GPU (NVLink/PCIe P2P) access is available."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.can_device_access_peer(src, dst))
    except Exception:
        return False


def enable_p2p(src: int, dst: int) -> bool:
    """Attempt to enable peer access. Returns True if successful."""
    try:
        with torch.cuda.device(src):
            torch.cuda.enable_peer_access(dst)
        return True
    except torch.cuda.CudaError:
        return False  # already enabled or not supported


def device_info(device_idx: int) -> dict:
    """Return key properties of a CUDA device."""
    props = torch.cuda.get_device_properties(device_idx)
    return {
        "name":          props.name,
        "total_memory":  props.total_memory,
        "sm_count":      props.multi_processor_count,
        "compute_cap":   f"{props.major}.{props.minor}",
        "clock_mhz":     props.clock_rate // 1000,
    }


def validate_devices(prefill_device: int, decode_device: int) -> None:
    """Raise if the device configuration is invalid."""
    n = torch.cuda.device_count()
    if prefill_device >= n:
        raise ValueError(f"prefill_device={prefill_device} but only {n} GPUs available")
    if decode_device >= n:
        raise ValueError(f"decode_device={decode_device} but only {n} GPUs available")
    if prefill_device == decode_device:
        raise ValueError(
            f"prefill_device and decode_device must be different. "
            f"Got {prefill_device} for both. For single-GPU mode use the model directly."
        )
