import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import dataclasses
    from pathlib import Path
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from scipy import signal

    from dl_02456.kinetics.config import KineticConfig
    from dl_02456.kinetics.data import build_subject_region_tensors, load_subject
    from dl_02456.kinetics.ref_fit import fit_reference_model
    from dl_02456.kinetics.training import run_single_curve_experiment
    from dl_02456.utils.fig_styling import PLOT_STYLE, TEXTWIDTH

    torch.set_default_dtype(torch.float64)


@app.cell
def _():
    curves = (
        ("EB01", "Neocortex"),
        ("EB01", "Striatum"),
        ("EB01", "Total_hippocampus"),
        ("EB01", "Total_wm"),
        ("EB01", "Frontal Cortex"),
    )
    LINESTYLES = ["dotted", "solid", "dashed", "dashdot", (0, (3, 5, 1, 5))]
    return LINESTYLES, curves


@app.function
def solve_closed_form(exam, rate_constants, time, step=1/60) -> dict[str, np.ndarray]:
    K1, k2, k3 = rate_constants
    decay_rate = k2+k3
    grid = np.arange(0.0, time.max() + step, step)
    plasma = exam.plasma.eval(grid)

    def convolve(kernel:np.ndarray) -> np.ndarray:
        full_sum = signal.fftconvolve(plasma, kernel)[:grid.size]
        return step * (full_sum - 0.5 * (plasma[0] * kernel + plasma * kernel[0]))

    free = K1 * convolve(np.exp(-decay_rate * grid))
    bound = K1 * k3 / decay_rate * convolve(1.0 - np.exp(-decay_rate * grid))

    return {
        "plasma": exam.plasma.eval(time),
        "free": np.interp(time, grid, free),
        "bound": np.interp(time, grid, bound),
    }


@app.function
def predict(network, tensors, time) -> dict[str, np.ndarray]:
    """PIUNN curves in [kBq/ml] @ `time` [min]."""
    scaled_time = torch.as_tensor(time/tensors.time_scale).reshape(-1,1)

    with torch.no_grad():
        plasma, free, bound = network(scaled_time)

    return {
        "plasma": plasma.squeeze(1).numpy() * tensors.plasma_scale,
        "free": free.squeeze(1).numpy() * tensors.tissue_scale,
        "bound": bound.squeeze(1).numpy() * tensors.tissue_scale,
    }


@app.function
def relative_l2_errors(prediction, closed_form) -> dict[str, float]:
    errors = {
        f"l2/{name}": np.linalg.norm(prediction[name] - closed_form[name])
        / np.linalg.norm(closed_form[name])
        for name in ("plasma", "free", "bound")
    }
    tissue_prediction = prediction["free"] + prediction["bound"]
    tissue_closed_form = closed_form["free"] + closed_form["bound"]
    errors["l2/tissue"] = np.linalg.norm(tissue_prediction - tissue_closed_form) / np.linalg.norm(
        tissue_closed_form
    )
    return errors


@app.function
def net_influx_rate(rate_constants) -> float:
    K1, k2, k3 = rate_constants
    return K1 * k3 / (k2 + k3)


@app.function
def run_curve(base_config, subject_id, region_name) -> dict:
    """Train the step 1 PINN on one curve and log its L2 error to the closed form during training."""
    config = dataclasses.replace(
        base_config, subject_id=subject_id, region_name=region_name, run=f"task_3_3_{subject_id}_{region_name}"
    )
    torch.set_default_dtype(config.dtype)
    exam = load_subject(Path(config.dataset_dir), subject_id)
    # the same scaling as inside run_single_curve_experiment.
    # needed to convert the PINN output
    tensors = build_subject_region_tensors(
        exam, region_name, config.time_scale, config.collocation_point_count, config.smallest_collocation_time
    )
    reference = fit_reference_model(exam, region_name, blood_vol_frac=config.V_b)
    reference_rates = tuple(float(reference[key]) for key in ("K1", "k2", "k3"))
    time = np.linspace(0.0, float(exam.frame_end[-1]), 1000)  # 1000=eval point count
    closed_form = solve_closed_form(exam, reference_rates, time)

    network, _, history, _ = run_single_curve_experiment(
        config, eval=lambda net: relative_l2_errors(predict(net, tensors, time), closed_form)
    )
    pinn_rates = tuple(value.item() for value in network.rate_constants())
    return {
        "label": f"{subject_id} {region_name}",
        "exam": exam,
        "time": time,
        "history": history,
        "closed_form": closed_form,
        "prediction": predict(network, tensors, time),
        "reference_rates": reference_rates,
        "pinn_rates": pinn_rates,
        "own_closed_form": solve_closed_form(exam, pinn_rates, time),
    }


@app.function
def cum_iters(history) -> tuple[np.ndarray, int]:
    first_phase = history[0]["phase"]
    first_count = max(row["iteration"] for row in history if row["phase"] == first_phase) + 1
    steps = [row["iteration"] + (0 if row["phase"] == first_phase else first_count) for row in history]
    return np.asarray(steps), first_count


@app.cell
def _(curves):
    _base_config = KineticConfig.load("task_3_test_v1")
    results = [run_curve(_base_config, _subject, _region) for _subject, _region in curves]
    return (results,)


@app.cell
def _(LINESTYLES, results, training_figure):
    _quantities = (
        ("loss/total", "Training loss"),
        ("l2/tissue", "Rel. $L_2$ error, $C_F + C_B$"),
        ("l2/free", "Rel. $L_2$ error, $C_F$"),
        ("l2/bound", "Rel. $L_2$ error, $C_B$"),
    )

    with plt.rc_context(PLOT_STYLE):
        training_fig, _axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.2), sharex=True)
        for _curve_index, (_result, _style) in enumerate(zip(results, LINESTYLES)):
            _steps, _first_count = cum_iters(_result["history"])
            for _axis, (_key, _) in zip(_axes.flat, _quantities):
                _axis.semilogy(
                    _steps, [_row[_key] for _row in _result["history"]],
                    linestyle=_style, color=f"C{_curve_index}", label=_result["label"],
                )
        for _axis, (_, _ylabel) in zip(_axes.flat, _quantities):
            _axis.axvline(_first_count, color="grey", linewidth=0.6)
            _axis.set_ylabel(_ylabel)
        for _axis in _axes[1]:
            _axis.set_xlabel("Iteration (L-BFGS after the grey line)")
        _handles, _labels = _axes[0, 0].get_legend_handles_labels()
        training_figure.legend(_handles, _labels, loc="outside lower center", ncols=5)

    training_fig
    # training_fig.savefig("task_3_3_training.pdf")


@app.cell
def _(LINESTYLES, results):
    with plt.rc_context(PLOT_STYLE):
        solution_figure, (_plasma_axis, _free_axis, _bound_axis) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.6))
        _exam = results[0]["exam"]
        _plasma_axis.plot(_exam.plasma.time, _exam.plasma.activity, ".", color="grey", markersize=1.5, label="Measured")
        for _curve_index, (_result, _style) in enumerate(zip(results, LINESTYLES)):
            _color = f"C{_curve_index}"
            _time, _closed, _pinn = _result["time"], _result["closed_form"], _result["prediction"]
            _plasma_axis.plot(_time[1:], _pinn["plasma"][1:], linestyle=_style, color=_color)
            for _axis, _name in ((_free_axis, "free"), (_bound_axis, "bound")):
                _axis.plot(
                    _time, _closed[_name], linestyle=_style, color=_color, linewidth=0.9,
                    label=_result["label"],
                )
                _axis.plot(
                    _time[::40], _pinn[_name][::40], "o", color=_color, markersize=2.5, markerfacecolor="none"
                )
        _handles, _labels = _free_axis.get_legend_handles_labels()
        solution_figure.legend(_handles, _labels, loc="outside lower center", ncols=5)
        _plasma_axis.set_xscale("log")
        _plasma_axis.set_title("$C_P$ (PINN: lines)")
        _plasma_axis.set_ylabel("Activity [kBq/mL]")
        _plasma_axis.legend(loc="upper right")
        _free_axis.set_title("$C_F$")
        _bound_axis.set_title("$C_B$")
        _bound_axis.legend([plt.Line2D([], [], color="black", linewidth=0.9), plt.Line2D([], [], marker="o", linestyle="none", color="black", markersize=2.5, markerfacecolor="none")], ["Closed form", "PINN"], loc="upper left")
        for _axis in (_plasma_axis, _free_axis, _bound_axis):
            _axis.set_xlabel("Time [min]")
    # solution_figure.savefig("task_3_3_solutions.pdf")
    solution_figure


@app.cell
def _(results):
    _rows = [  # markdown table format!! pretty smart if you ask me.
        "| Curve | PINN $K_1$, $k_2$, $k_3$ | Reference $K_1$, $k_2$, $k_3$ | $K_i$ PINN/reference "
        "| $L_2$ $C_P$ | $L_2$ $C_F$ | $L_2$ $C_B$ | $L_2$ $C_F$+$C_B$ | $L_2$ $C_F$+$C_B$ (own rates) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _result in results:
        _final = _result["history"][-1]
        _pinn = _result["pinn_rates"]
        _reference = _result["reference_rates"]
        _own_error = relative_l2_errors(_result["prediction"], _result["own_closed_form"])["l2/tissue"]
        _rows.append(
            f"| {_result['label']} | {_pinn[0]:.4f}, {_pinn[1]:.4f}, {_pinn[2]:.4f} | {_reference[0]:.4f}, {_reference[1]:.4f}, {_reference[2]:.4f} | {net_influx_rate(_pinn):.4f} / {net_influx_rate(_reference):.4f} | {_final['l2/plasma']:.1e} | {_final['l2/free']:.1e} | {_final['l2/bound']:.1e} | {_final['l2/tissue']:.1e} | {_own_error:.1e} |"
        )

    mo.md("\n".join(_rows))


if __name__ == "__main__":
    app.run()
