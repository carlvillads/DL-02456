"""MLFlow tracking setup."""

import os
import platform
import socket
from pathlib import Path

import mlflow
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
TRACKING_URI_DEFAULT = f"sqlite:///{ROOT_DIR.joinpath('mlflow.db').as_posix()}"


def configure_tracking_mlflow(experiment_name: str) -> str:
    """Config tracking to mlflow for experiment."""
    tracking_uri = os.environ.get("TRACKING_URI_MLFLOW_02456", TRACKING_URI_DEFAULT)
    mlflow.set_tracking_uri(tracking_uri)
    is_local_run = tracking_uri == TRACKING_URI_DEFAULT
    if is_local_run and mlflow.get_experiment_by_name(experiment_name) is None:
        artifact_location = (ROOT_DIR.joinpath("mlruns", experiment_name)).as_uri()
        mlflow.create_experiment(experiment_name, artifact_location)
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def describe_run_device(device: torch.device) -> str:
    """Processor and machine used for run."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple Silicon"
    return platform.processor() or platform.machine()


def collect_tags(device: torch.device, dtype: torch.dtype) -> dict[str, str]:
    """Device info for run."""
    tags = {
        "host.name": socket.gethostname(),
        "host.platform": platform.platform(),
        "python.version": platform.python_version(),
        "torch.version": torch.__version__,
        "torch.cuda_version": torch.version.cuda,
        "device.type": device.type,
        "device.name": describe_run_device(device),
        "precision": str(dtype).removeprefix("torch."),
    }
    return {key: value for key, value in tags.items() if value is not None}
