"""Device selection: CUDA > MPS (Apple Silicon) > CPU."""
import os

import torch


def get_device(name="auto"):
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Older ops may fall back to CPU; this keeps them from crashing.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return torch.device("mps")
    return torch.device("cpu")


def amp_enabled(device, requested="auto"):
    """AMP is reliable on CUDA. On MPS it exists but is flaky; default off there."""
    if requested in (False, "off", "0", "false", "no"):
        return False
    if requested in (True, "on", "1", "true", "yes"):
        return device.type in ("cuda", "mps")
    return device.type == "cuda"


def autocast(device, enabled):
    if not enabled:
        from contextlib import nullcontext
        return nullcontext()
    dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
    return torch.amp.autocast(device.type, enabled=True, dtype=dtype)
