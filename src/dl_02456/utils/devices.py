"""Device selector."""

import torch


def select_device(pref: str) -> torch.device:
    """
    Select the device to run torch on.

    If `pref` is set to `"auto"`, it will pick the best available device.
    Else, if the preference is set specifically, that will be chosen.
    """
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")
