"""Plotting functions for the damped harmonic oscillator."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.oscillator.data import (
    INFERENCE_INTERVAL,
    TRAINING_INTERVAL,
    OscillatorParams,
    compute_exact_displacement,
    generate_eval_times,
)
from dl_02456.oscillator.eval import Evaluation
from dl_02456.utils.fig_styling import FIGURE_FORMATS, PLOT_STYLE

_EXACT_COLOR = "C0"
_PRED_COLOR = "C1"
_DATA_COLOR = "C2"
_COLLOC_COLOR = "C3"
_TRAIN_INTERVAL_COLOR = "C7"


def plot_reference(
    axis: Axes,
    params: OscillatorParams,
    t_data: torch.Tensor | None = None,
    x_data: torch.Tensor | None = None,
    training_interval: tuple[float, float] = TRAINING_INTERVAL,
    evaluation_interval: tuple[float, float] = INFERENCE_INTERVAL,
    evaluation_point_count: int = 500,
) -> Axes:
    """Plot exact solution, training interval, and training data if it isn't `None`."""
    t = generate_eval_times(evaluation_point_count, evaluation_interval)
    axis.axvspan(
        *training_interval,
        color=_TRAIN_INTERVAL_COLOR,
        alpha=0.15,
        zorder=0,
        label="Training interval",
    )
    axis.plot(
        t,
        compute_exact_displacement(t, params),
        color=_EXACT_COLOR,
        linewidth=1.5,
        zorder=1,
        label="Exact solution",
    )
    if t_data is not None:
        axis.scatter(t_data, x_data, s=18, color=_DATA_COLOR, zorder=3, label="Training data")

    axis.set_xlabel("t")
    axis.set_ylabel("x(t)")
    return axis


def plot_prediction(
    axis: Axes,
    t: torch.Tensor,
    x: torch.Tensor,
    label: str = "Network prediction",
    color: str | None = _PRED_COLOR,
) -> Axes:
    """Plot network prediction."""
    axis.plot(t, x, color=color, zorder=2, label=label)
    return axis


def plot_collocation_points(axis: Axes, t_colloc: torch.Tensor) -> Axes:
    """Mark collocation points as ticks along the bottom."""
    t_colloc = t_colloc.flatten()
    axis.plot(
        t_colloc,
        torch.zeros_like(t_colloc),
        linestyle="none",
        marker="|",
        markersize=6,
        color=_COLLOC_COLOR,
        transform=axis.get_xaxis_transform(),
        clip_on=False,
        label="Collocation points",
    )
    return axis


def plot_loss_history(axis: Axes, loss_history: list[float], label: str | None = None) -> Axes:
    """Plot loss history on a logarithmic scale."""
    axis.semilogy(loss_history, linewidth=1.0, label=label)
    axis.set_xlabel("Iteration")
    axis.set_ylabel(r"$\mathcal{L}$")
    axis.set_xlim(0, len(loss_history))
    return axis


def create_solution_figure(
    evaluation: Evaluation,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    config: OscillatorConfig,
    t_colloc: torch.Tensor | None = None,
) -> Figure:
    """
    Network prediction against the exact solution.

    Additionally pass `t_colloc` to the function to also mark the collocation points of the physics loss.
    """
    with plt.rc_context(PLOT_STYLE):
        figure, axis = plt.subplots()

        plot_reference(
            axis,
            config.oscillator_params,
            t_data,
            x_data,
            training_interval=config.training_interval,
            evaluation_interval=config.inference_interval,
            evaluation_point_count=config.eval_resolution,
        )
        plot_prediction(axis, evaluation.times, evaluation.prediction)
        if t_colloc is not None:
            plot_collocation_points(axis, t_colloc)

        axis.set_xlim(*config.inference_interval)
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)

    return figure


def create_loss_fig(loss_history: list[float]) -> Figure:
    """Total training loss per iter."""
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots()
        plot_loss_history(ax, loss_history)

    return fig


def save_figure(figure: Figure, save_dir: Path, name: str) -> list[Path]:
    """Save `figure` as png, svg and pdf in `save_dir`."""
    save_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    with plt.rc_context(PLOT_STYLE):
        for file_format in FIGURE_FORMATS:
            path = save_dir.joinpath(f"{name}.{file_format}")
            figure.savefig(path)
            paths.append(path)

    return paths
