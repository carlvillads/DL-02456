"""MLflow tracking setup and logging helpers."""

import logging
import os
import platform
import socket
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import torch
from mlflow.data.numpy_dataset import NumpyDataset

ROOT_DIR = Path(__file__).resolve().parents[2]
TRACKING_URI = f"sqlite:///{ROOT_DIR.joinpath('mlflow.db').as_posix()}"

# stop annoying info log
os.environ.setdefault("MLFLOW_UV_AUTO_DETECT", "false")
# disable telemtry
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")


# stop annoying pickle warninig
class _PickleWarningFilter(logging.Filter):
    """Class to stop MLflow warning about pickles..."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Keep every record except the pickle warning."""
        return "Pickle or CloudPickle" not in record.getMessage()


logging.getLogger("mlflow.pytorch").addFilter(_PickleWarningFilter())


def configure_tracking_mlflow(experiment_name: str) -> None:
    """Config tracking to mlflow for experiment."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        artifact_location = ROOT_DIR.joinpath("mlruns", experiment_name).as_uri()
        mlflow.create_experiment(experiment_name, artifact_location)
    mlflow.set_experiment(experiment_name)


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
        "mlflow.source.git.commit": get_git_commit(),
    }
    return {key: value for key, value in tags.items() if value is not None}


# this is useful in case we find a bug in the model code and have to rerun a training, then we can
# see what version of the code each model was trained on.
def get_git_commit() -> str | None:
    """Return the hash of the currently checked-out commit."""
    try:
        completed_process = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
        )
    except OSError, subprocess.CalledProcessError:
        return None
    return completed_process.stdout.strip()


def log_np_dataset(
    name: str, context: str, features: torch.Tensor, targets: torch.Tensor | None = None
) -> NumpyDataset:
    """Record tensors as a dataset input of the current active run and then return the dataste."""
    dataset = mlflow.data.from_numpy(
        features.detach().cpu().numpy(),
        targets=targets.detach().cpu().numpy() if targets is not None else None,
        name=name,
    )
    mlflow.log_input(dataset, context=context)
    return dataset


def find_latest_run_id(experiment_name: str, run_name: str) -> str:
    """See <https://mlflow.org/docs/latest/ml/tracking/>."""
    mlflow.set_tracking_uri(TRACKING_URI)
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        filter_string=f"attributes.run_name = '{run_name}' AND attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    if len(runs) == 0:
        raise ValueError(f"No finished run called '{run_name}' in experiment '{experiment_name}'.")
    return runs[0].info.run_id


def load_logged_history(run_id: str) -> list[dict[str, float]]:
    """See <https://mlflow.org/docs/latest/ml/tracking/>."""
    mlflow.set_tracking_uri(TRACKING_URI)
    return mlflow.artifacts.load_dict(f"runs:/{run_id}/training/history.json")["history"]


def load_logged_predictions(run_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Log predicctions for ml flow."""
    mlflow.set_tracking_uri(TRACKING_URI)
    table = mlflow.artifacts.load_dict(f"runs:/{run_id}/evaluation/predictions.json")
    t_column = table["columns"].index("t")
    x_column = table["columns"].index("x_predicted")

    t = np.array([row[t_column] for row in table["data"]])
    x_predicted = np.array([row[x_column] for row in table["data"]])
    return t, x_predicted
