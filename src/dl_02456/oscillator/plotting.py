"""Plotting functions for the damped harmonic oscillator."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
_PREDICTION_COMPARISON_COLORS = ("C1", "C3", "C4", "C5", "C6", "C8", "C9")
_LOSS_COMPARISON_COLORS = ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9")
LOSS_TERM_LABELS = {
    "train/total_loss": r"$\mathcal{L}$",
    "train/data_loss": r"$\mathcal{L}_\mathrm{data}$",
    "train/physics_loss": r"$\mathcal{L}_\mathrm{phys}$",
    # "train/ic_loss": r"$\mathcal{L}_\mathrm{IC}$",
}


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
        zorder=1,
        label="Exact solution",
    )
    if t_data is not None:
        axis.plot(
            t_data,
            x_data,
            linestyle="none",
            marker="o",
            color=_DATA_COLOR,
            zorder=4,
            label="Training data",
        )

    axis.set_xlabel(r"$t$")
    axis.set_ylabel(r"$x(t)$")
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
        markersize=4,
        markeredgewidth=0.6,
        color=_COLLOC_COLOR,
        transform=axis.get_xaxis_transform(),
        clip_on=False,
        label="Collocation points",
    )
    return axis


# Maybe not needed anymore?
def plot_loss_history(axis: Axes, loss_history: list[float], label: str | None = None) -> Axes:
    """Plot loss history on a logarithmic scale."""
    axis.semilogy(loss_history, linewidth=1.0, label=label)
    axis.set_xlabel("Iteration")
    axis.set_ylabel(r"$\mathcal{L}$")
    axis.set_xlim(0, len(loss_history))
    return axis


def add_legend(axis: Axes, title: str | None = None, n_cols: int = 4) -> None:
    """Add legend inside the axes if it is short enough, else below the axes."""
    handles, labels = axis.get_legend_handles_labels()
    # move legends out and below a figure if the number of entries are above this value
    if len(labels) <= 5:
        # "best" doc: <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.legend.html>
        axis.legend(loc="best", title=title)
    else:
        axis.figure.legend(handles, labels, loc="outside lower center", ncols=n_cols, title=title)


def plot_loss_terms(axis: Axes, history: list[dict[str, float]]) -> Axes:
    """Plot the total loss and loss terms against the iteration."""
    iterations = [entry["iteration"] for entry in history]
    for metric_key, label in LOSS_TERM_LABELS.items():
        values = [entry[metric_key] for entry in history]
        axis.semilogy(iterations, values, label=label)

    # <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.grid.html>
    axis.grid(axis="y", which="major")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Loss")
    axis.set_xlim(0, iterations[-1])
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

        add_legend(axis)

    return figure


def create_loss_fig(history: list[dict[str, float]]) -> Figure:
    """Total loss and unweighted loss terms during training."""
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots()
        plot_loss_terms(ax, history)
        add_legend(ax)

    return fig


def create_loss_comparison_figure(
    histories: dict[str, list[dict[str, float]]],
    metric_key: str,
    legend_title: str | None = None,
) -> Figure:
    """One metric of several runs compared against the iteration."""
    if len(histories) > len(_LOSS_COMPARISON_COLORS):
        raise ValueError(
            f"This plot can only handle {len(_LOSS_COMPARISON_COLORS)} runs per figure. Got {len(histories)}."
        )

    with plt.rc_context(PLOT_STYLE):
        figure, axis = plt.subplots()

        for i, (label, history) in enumerate(histories.items()):
            iterations = [entry["iteration"] for entry in history]
            values = [entry[metric_key] for entry in history]
            axis.semilogy(iterations, values, color=_LOSS_COMPARISON_COLORS[i], label=label)

        axis.grid(axis="y", which="major")
        axis.set_xlabel("Iteration")
        axis.set_ylabel(LOSS_TERM_LABELS.get(metric_key, metric_key))
        axis.set_xlim(0, max(history[-1]["iteration"] for history in histories.values()))
        add_legend(axis, title=legend_title)

    return figure


def create_prediction_comparison_figure(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    config: OscillatorConfig,
    t_data: torch.Tensor | None = None,
    x_data: torch.Tensor | None = None,
    y_limits: tuple[float, float] | None = None,
) -> Figure:
    """Predictions of several runs against the exact solution."""
    if len(predictions) > len(_PREDICTION_COMPARISON_COLORS):
        raise ValueError(
            f"This plot can only handle {len(_PREDICTION_COMPARISON_COLORS)} runs per figure. Got {len(predictions)}."
        )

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
        for i, (label, (t, x)) in enumerate(predictions.items()):
            plot_prediction(axis, t, x, label=label, color=_PREDICTION_COMPARISON_COLORS[i])

        if y_limits is not None:
            axis.set_ylim(*y_limits)
        add_legend(axis, n_cols=3)

    return figure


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
