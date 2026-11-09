"""Plot generation functions for oscillator."""

from dl_02456.oscillator.data import (
    OscillatorParams,
    compute_actual_displacement,
    generate_eval_times,
)


def plot_reference(
    axis,
    params: OscillatorParams,
    training_interval: tuple[float, float],
    eval_point_count: int,
    eval_interval: tuple[float, float],
    training_times=None,
    training_displacements=None,
):
    evaluation_times = generate_eval_times(eval_point_count, eval_interval)
    axis.plot(
        evaluation_times,
        compute_actual_displacement(evaluation_times, params),
        color="black",
        linewidth=1.0,
        label="Exact solution",
    )
    axis.axvspan(*training_interval, color="tab:blue", alpha=0.08, label="Training interval")
    if training_times is not None:
        axis.scatter(
            training_times, training_displacements, color="tab:red", zorder=3, label="Training data"
        )
    axis.set_xlabel("t")
    axis.set_ylabel("x(t)")
    axis.legend()
    return axis
