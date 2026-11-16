"""Train a model specified by a config file, and record with MLFlow."""

import argparse
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import torch
from matplotlib.figure import Figure

from dl_02456.models import TrajectoryModel, build_model
from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.oscillator.data import generate_training_data
from dl_02456.oscillator.eval import Evaluation, evaluate
from dl_02456.oscillator.plotting import plot_training_result
from dl_02456.oscillator.training import train
from dl_02456.tracking import collect_tags, configure_tracking_mlflow
from dl_02456.utils.config import ExperimentConfig
from dl_02456.utils.devices import select_device

CHECKPOINT_DIR = "checkpoint"


@dataclass
class RunResult:
    """Run results.

    Display
    -----
    Run ID as str
    Model used: Trajectory Model
    Loss history as float
    Figure
    """

    run_id: str
    model: TrajectoryModel
    loss_history: list[float]
    evaluation: Evaluation
    figure: Figure


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def save_checkpoint(
    path: Path, model: TrajectoryModel, config: ExperimentConfig, metrics: dict[str, float]
) -> None:
    """Save parameters together with the config."""
    torch.save(
        {"model_state_dict": model.state_dict(), "config": config.as_dict(), "metrics": metrics},
        path,
    )


def run_experiment(config: OscillatorConfig) -> RunResult:
    """Train, eval, record 1 experiment."""
    torch.manual_seed(config.seed)
    torch.set_default_dtype(config.dtype)
    device = select_device(config.device)
    if device.type == "mps" and config.dtype == torch.float64:
        raise ValueError(
            "MPS (apple scilicon) does not support float64 (i think). Set 'device: cpu' or lower precision."
        )

    training_times, training_displacements = generate_training_data(
        config.point_count,
        config.training_interval,
        config.oscillator_params,
        config.sampling_method,
        config.seed,
    )
    training_times = training_times.to(device)
    training_displacements = training_displacements.to(device)

    model = build_model(config).to(device)

    tracking_uri = configure_tracking_mlflow(config.experiment_name)
    print(f"Tracking URI: {tracking_uri}")

    with mlflow.start_run(run_name=config.run) as run:
        mlflow.set_tags(collect_tags(device, config.dtype))
        mlflow.log_params(config.as_dict())
        mlflow.log_dict(config.as_dict(), "config.yaml")

        def record(metrics: dict[str, float], iteration: int) -> None:
            mlflow.log_metrics(metrics, step=iteration)

        start_time = time.perf_counter()
        loss_history = train(model, training_times, training_displacements, config, record)
        mlflow.log_metric("training_duration_seconds", time.perf_counter() - start_time)

        evaluation = evaluate(model, config, device)
        mlflow.log_metrics(evaluation.metrics)

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "model.pt"
            save_checkpoint(checkpoint_path, model, config, evaluation.metrics)
            mlflow.log_artifact(str(checkpoint_path), CHECKPOINT_DIR)

        figure = plot_training_result(
            evaluation, training_times.cpu(), training_displacements.cpu(), loss_history, config
        )
        mlflow.log_figure(figure, "solution.png")
        print(f"Run {run.info.run_id} finished.")

    return RunResult(run.info.run_id, model, loss_history, evaluation, figure)


def main() -> None:  # noqa: D103
    result = run_experiment(OscillatorConfig.load(parse_args().config))
    plt.close(result.figure)


if __name__ == "__main__":
    main()
