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
from dl_02456.oscillator.data import generate_collocation_times, generate_training_data
from dl_02456.oscillator.eval import Evaluation, evaluate
from dl_02456.oscillator.plotting import create_loss_fig, create_solution_figure, save_figure
from dl_02456.oscillator.training import train
from dl_02456.tracking import ROOT_DIR, collect_tags, configure_tracking_mlflow
from dl_02456.utils.config import ExperimentConfig
from dl_02456.utils.devices import select_device

CHECKPOINT_DIR = "checkpoint"
FIG_DIR = ROOT_DIR.joinpath("figures")


@dataclass
class RunResult:
    """Run results.

    Parameters
    ----------
    run_id : str
    model : TrajectoryModel
    loss_history : list of float
    evaluation : oscillator.eval.Evaluation
    solution_figure : Figure
    loss_figure : Figure
    figure_dir : Path
    """

    run_id: str
    model: TrajectoryModel
    loss_history: list[float]
    evaluation: Evaluation
    solution_figure: Figure
    loss_figure: Figure
    figure_dir: Path


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--silent-plots",
        action="store_true",
        help="Save plots without opening them after the run.",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=FIG_DIR,
        help=f"Directory to save the plots in (default: {FIG_DIR}).",
    )
    return parser.parse_args()


def save_checkpoint(
    path: Path, model: TrajectoryModel, config: ExperimentConfig, metrics: dict[str, float]
) -> None:
    """Save parameters together with the config."""
    torch.save(
        {"model_state_dict": model.state_dict(), "config": config.as_dict(), "metrics": metrics},
        path,
    )


def run_experiment(config: OscillatorConfig, fig_dir: Path = FIG_DIR) -> RunResult:
    """Train, eval, record 1 experiment."""
    torch.manual_seed(config.seed)
    torch.set_default_dtype(config.dtype)
    device = select_device(config.device)
    if device.type == "mps" and config.dtype == torch.float64:
        raise ValueError(
            "MPS (apple scilicon) does not support float64 (i think). Set 'device: cpu' or lower precision."
        )

    t_data, x_data = generate_training_data(
        config.point_count,
        config.training_interval,
        config.oscillator_params,
        config.sampling_method,
        config.seed,
    )
    t_data = t_data.to(device)
    x_data = x_data.to(device)

    model = build_model(config).to(device)

    t_colloc = generate_collocation_times(
        config.collocation_point_count, config.inference_interval
    ).to(device)

    tracking_uri = configure_tracking_mlflow(config.experiment_name)
    print(f"Tracking URI: {tracking_uri}")

    with mlflow.start_run(run_name=config.run) as run:
        mlflow.set_tags(collect_tags(device, config.dtype))
        mlflow.log_params(config.as_dict())
        mlflow.log_dict(config.as_dict(), "config.yaml")

        def record(metrics: dict[str, float], iteration: int) -> None:
            mlflow.log_metrics(metrics, step=iteration)

        start_time = time.perf_counter()
        loss_history = train(model, t_data, x_data, t_colloc, config, record)
        mlflow.log_metric("training_duration_seconds", time.perf_counter() - start_time)

        evaluation = evaluate(model, config, device)
        mlflow.log_metrics(evaluation.metrics)

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "model.pt"
            save_checkpoint(checkpoint_path, model, config, evaluation.metrics)
            mlflow.log_artifact(str(checkpoint_path), CHECKPOINT_DIR)

        # Only mark the collocation points if physics loss is used!
        solution_figure = create_solution_figure(
            evaluation,
            t_data.cpu(),
            x_data.cpu(),
            config,
            t_colloc.cpu() if config.lambda_phys > 0 else None,
        )
        loss_figure = create_loss_fig(loss_history)

        run_figure_dir = fig_dir / config.experiment_name / f"{config.run}_{run.info.run_id[:8]}"
        save_figure(solution_figure, run_figure_dir, "solution")
        save_figure(loss_figure, run_figure_dir, "loss")
        mlflow.log_artifacts(str(run_figure_dir), "figures")

        print(f"Figures saved to {run_figure_dir}")
        print(f"Run {run.info.run_id} finished.")

    return RunResult(
        run.info.run_id,
        model,
        loss_history,
        evaluation,
        solution_figure,
        loss_figure,
        run_figure_dir,
    )


def main() -> None:
    """Run one experiment."""
    args = parse_args()
    run_experiment(OscillatorConfig.load(args.config), args.figure_dir)

    if args.silent_plots:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
