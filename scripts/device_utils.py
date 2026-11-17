"""Small helpers shared by the trainers for choosing CPU/GPU and saving portable checkpoints."""

import torch


def resolve_device(name):
    """Return a torch.device for 'cpu', 'cuda' or 'cuda:N'; fail early if CUDA is requested but missing."""
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"--device {name} was requested, but PyTorch cannot see a GPU "
            f"(torch {torch.__version__}, CUDA build: {torch.version.cuda})."
        )
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device: {name}")
    return device


def to_cpu(obj):
    """Recursively move all tensors in a (nested) checkpoint structure to the CPU.

    Tensors that are already on the CPU are returned unchanged, so CPU runs save exactly
    what they saved before.
    """
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    if isinstance(obj, dict):
        result = type(obj)((key, to_cpu(value)) for key, value in obj.items())
        if hasattr(obj, "_metadata"):  # state_dict version info used by load_state_dict
            result._metadata = obj._metadata
        return result
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(value) for value in obj)
    return obj
