"""Train a model specified by a config file, and record with MLflow."""

import argparse
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch
from matplotlib.figure import Figure
from mlflow.models.model import ModelInfo

from dl_02456.models import TrajectoryModel, build_model
from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.oscillator.data import generate_collocation_times, generate_training_data
from dl_02456.oscillator.eval import Evaluation, evaluate
from dl_02456.oscillator.plotting import create_loss_fig, create_solution_figure, save_figure
from dl_02456.oscillator.training import train
from dl_02456.tracking import (
    ROOT_DIR,
    collect_tags,
    configure_tracking_mlflow,
    log_np_dataset,
)
from dl_02456.utils.config import ExperimentConfig
from dl_02456.utils.devices import select_device

FIG_DIR = ROOT_DIR.joinpath("figures")


@dataclass
class RunResult:
    """Run results.

    Parameters
    ----------
    run_id : str
    model_id : str
    model : TrajectoryModel
    loss_history : list of float
    evaluation : oscillator.eval.Evaluation
    solution_figure : Figure
    loss_figure : Figure
    figure_dir : Path
    """

    run_id: str
    model_id: str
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


def collect_params(config: OscillatorConfig, model: TrajectoryModel) -> dict[str, Any]:
    """Return the config values + derived quantities."""
    params = {key: value for key, value in config.as_dict().items() if key != "description"}
    oscillator = config.oscillator_params
    # numel -> number of elements
    params["derived.parameter_count"] = sum(p.numel() for p in model.parameters())
    params["derived.delta"] = oscillator.delta
    params["derived.omega_0"] = oscillator.omega_0
    params["derived.omega"] = oscillator.omega

    return params


def save_checkpoint(
    path: Path, model: TrajectoryModel, config: ExperimentConfig, metrics: dict[str, float]
) -> None:
    """Save parameters together with the config."""
    torch.save(
        {"model_state_dict": model.state_dict(), "config": config.as_dict(), "metrics": metrics},
        path,
    )


def log_traj_model(
    model: TrajectoryModel, config: OscillatorConfig, evaluation: Evaluation
) -> ModelInfo:
    """Log as an MLflow model."""
    with tempfile.TemporaryDirectory() as temp_dict:
        checkpoint_path = Path(temp_dict).joinpath("state_dict.pt")
        save_checkpoint(checkpoint_path, model, config, evaluation.metrics)
        return mlflow.pytorch.log_model(
            model,
            name=config.run,
            serialization_format="pickle",  # it had to be done, even though i HATE this format.
            extra_files=[str(checkpoint_path)],
            pip_requirements=["torch"],
        )


def log_run_arrays(
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    t_colloc: torch.Tensor,
    loss_history: list[float],
    evaluation: Evaluation,
) -> None:
    """Log raw arrays used for the figures so we have the possibility of remaking them without re-training."""
    mlflow.log_table(
        {
            "t": evaluation.times.squeeze(1).tolist(),
            "x_predicted": evaluation.prediction.squeeze(1).tolist(),
            "x_exact": evaluation.exact.squeeze(1).tolist(),
        },
        "evaluation/predictions.json",
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        dir_ = Path(temp_dir)
        np.savez(
            dir_.joinpath("training_points.npz"),
            t_data=t_data.cpu().numpy(),
            x_data=x_data.cpu().numpy(),
            t_colloc=t_colloc.cpu().numpy(),
        )
        np.save(dir_.joinpath("loss_history.npy"), np.asarray(loss_history))
        mlflow.log_artifact(str(dir_.joinpath("training_points.npz")), "data")
        mlflow.log_artifact(str(dir_.joinpath("loss_history.npy")), "training")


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

    # should collocation times be recalculated for every iteration?
    # maybe it could improve performance, idk.
    t_colloc = generate_collocation_times(
        config.collocation_point_count, config.inference_interval
    ).to(device)

    configure_tracking_mlflow(config.experiment_name)
    params = collect_params(config, model)

    with mlflow.start_run(
        run_name=config.run,
        nested=mlflow.active_run() is not None,
        description=config.description or None,
    ) as run:
        mlflow.set_tags(collect_tags(device, config.dtype))
        mlflow.log_params(params)
        mlflow.log_dict(config.as_dict(), "config.yaml")

        log_np_dataset("oscillator_observations", "training", t_data, x_data)
        log_np_dataset("oscillator_collocation_points", "collocation", t_colloc)

        def record(metrics: dict[str, float], iteration: int) -> None:
            mlflow.log_metrics(metrics, step=iteration)

        start_time = time.perf_counter()
        loss_history = train(model, t_data, x_data, t_colloc, config, record)
        mlflow.log_metric("train/duration_seconds", time.perf_counter() - start_time)

        evaluation = evaluate(model, config, device)
        evaluation_dataset = log_np_dataset(
            "oscillator_evaluation_grid", "evaluation", evaluation.times, evaluation.exact
        )
        model_info = log_traj_model(model, config, evaluation)
        mlflow.log_metrics(
            {f"eval/{key}": value for key, value in evaluation.metrics.items()},
            dataset=evaluation_dataset,
        )

        log_run_arrays(t_data, x_data, t_colloc, loss_history, evaluation)

        # Only mark the collocation points if physics loss is used!
        solution_figure = create_solution_figure(
            evaluation,
            t_data.cpu(),
            x_data.cpu(),
            config,
            t_colloc.cpu() if config.lambda_phys > 0 else None,
        )
        loss_figure = create_loss_fig(loss_history)

        run_figure_dir = fig_dir.joinpath(
            config.experiment_name, f"{config.run}_{run.info.run_id[:8]}"
        )
        save_figure(solution_figure, run_figure_dir, "solution")
        save_figure(loss_figure, run_figure_dir, "loss")
        mlflow.log_artifacts(str(run_figure_dir), "figures")

        print(f"Figures saved to {run_figure_dir}")
        print(f"Run {run.info.run_id} finished (model {model_info.model_id}).")

    return RunResult(
        run.info.run_id,
        model_info.model_id,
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
