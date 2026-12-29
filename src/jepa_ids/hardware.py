import platform
import sys

from .errors import GateError


def _torch():
    try:
        import torch
    except ImportError as error:
        raise GateError("PyTorch is required for training; run scripts/boot.sh first") from error
    return torch


def hardware_report(requested="auto"):
    torch = _torch()
    cuda_available = bool(torch.cuda.is_available())
    mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    if requested == "auto":
        device = "cuda" if cuda_available else "mps" if mps_available else "cpu"
    else:
        device = requested
    if device == "cuda" and not cuda_available:
        raise GateError("CUDA was explicitly requested but is not available")
    if device == "mps" and not mps_available:
        raise GateError("MPS was explicitly requested but is not available")
    if device not in {"cpu", "cuda", "mps"}:
        raise GateError(f"Unsupported device: {device}")
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "requested_device": requested,
        "device": device,
        "mps_selected": device == "mps",
        "mps_tested": False,
        "hardware_note": "Availability and selection are reported here; MPS execution is marked tested only after a completed training run.",
    }


def resolve_device(requested="auto"):
    report = hardware_report(requested)
    return _torch().device(report["device"]), report
