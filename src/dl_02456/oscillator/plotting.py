"""Plotting functions for the damped harmonic oscillator."""

import matplotlib.pyplot as plt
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


def plot_reference(
    axis,
    params: OscillatorParams,
    t_data=None,
    x_data=None,
    training_interval: tuple[float, float] = TRAINING_INTERVAL,
    evaluation_interval: tuple[float, float] = INFERENCE_INTERVAL,
    evaluation_point_count: int = 500,
):
    """Plot exact solution, training interval, and training data if it isn't `None`."""
    evaluation_times = generate_eval_times(evaluation_point_count, evaluation_interval)
    axis.plot(
        evaluation_times,
        compute_exact_displacement(evaluation_times, params),
        color="black",
        linewidth=1.0,
        label="Exact solution",
    )
    axis.axvspan(*training_interval, color="tab:blue", alpha=0.08, label="Training interval")
    if t_data is not None:
        axis.scatter(t_data, x_data, color="tab:red", zorder=3, label="Training data")
    axis.set_xlabel("t")
    axis.set_ylabel("x(t)")
    return axis


def plot_prediction(
    axis, times, prediction, label: str, color: str | None = "tab:orange", **kwargs
):
    """Plot network prediction."""
    axis.plot(times, prediction, color=color, label=label, **kwargs)
    return axis


def plot_loss_history(axis, loss_history, label: str | None = None):
    """Plot loss history on a logarithmic scale."""
    axis.semilogy(loss_history, label=label)
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Loss")
    return axis


def plot_training_result(
    evaluation: Evaluation,
    t_data,
    x_data,
    loss_history: list[float],
    config: OscillatorConfig,
) -> Figure:
    """Prediction against the exact solution (left) and the loss history (right)."""
    figure, (solution_axis, loss_axis) = plt.subplots(1, 2, figsize=(12, 4))
    plot_reference(
        solution_axis,
        config.oscillator_params,
        t_data,
        x_data,
        training_interval=config.training_interval,
        evaluation_interval=config.inference_interval,
        evaluation_point_count=config.eval_resolution,
    )
    plot_prediction(solution_axis, evaluation.times, evaluation.prediction, label="Network")
    solution_axis.legend()
    solution_axis.set_title(config.run)
    plot_loss_history(loss_axis, loss_history)
    loss_axis.set_title("Training loss")
    figure.tight_layout()
    return figure
