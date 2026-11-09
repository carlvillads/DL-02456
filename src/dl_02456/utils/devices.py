"""Device selector."""

import torch


def select_device() -> torch.device:
    """Select the best currently available device automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")
