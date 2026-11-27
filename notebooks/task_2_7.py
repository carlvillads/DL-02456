import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    from collections.abc import Sequence

    import matplotlib.pyplot as plt
    import mlflow
    import torch
    from matplotlib.figure import Figure

    from dl_02456.oscillator.config import OscillatorConfig
    from dl_02456.oscillator.data import compute_exact_displacement, generate_training_data
    from dl_02456.oscillator.plotting import (
        add_legend,
        create_loss_comparison_figure,
        create_prediction_comparison_figure,
        save_figure,
        LOSS_TERM_LABELS,
        _LOSS_COMPARISON_COLORS as LOSS_COMPARISON_COLORS,
    )
    from dl_02456.tracking import (
        ROOT_DIR,
        find_latest_run_id,
        load_logged_history,
        load_logged_predictions,
    )
    from dl_02456.utils.fig_styling import PLOT_STYLE

    torch.set_default_dtype(torch.float64)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Task 2.7
    """)


@app.cell
def _():
    runs = {
        "soft": ("dampened_oscillator_regularisation", "task_2_5_lphys_1e-3"),  # from task 2.5
        "hard": ("dampened_oscillator_hard_ic", "task_2_7_hard_ic_autograd"),  # ths task
    }
    config = OscillatorConfig.load("task_2_7_hard_ic_autograd")
    fig_dir = ROOT_DIR.joinpath("figures", "task_2_7")
    t_data, x_data = generate_training_data(
        config.point_count,
        config.training_interval,
        config.oscillator_params,
        config.sampling_method,
        config.seed,
    )
    return config, fig_dir, runs, t_data, x_data


@app.cell
def _(runs):
    # load runs
    histories = {}
    preds = {}
    run_metrics = {}

    for _label, (_experiment_name, _run_name) in runs.items():
        _run_id = find_latest_run_id(_experiment_name, _run_name)
        histories[_label] = load_logged_history(_run_id)
        preds[_label] = load_logged_predictions(_run_id)
        run_metrics[_label] = mlflow.get_run(_run_id).data.metrics
    return histories, preds, run_metrics


@app.cell
def _(histories, preds, run_metrics, runs):
    # how does the IC hold
    print(
        f"{'method':<16} {'|x(0) - 1|':>11} {'final L_IC':>11} "
        f"{'MSE t<0.5':>10} {'MSE t>0.5':>10} {'final loss':>11}"
    )
    print("\n")
    for _label in runs:
        _t, _x_predicted = preds[_label]  # evaluation grid starts at t = 0
        _final = histories[_label][-1]
        print(
            f"{_label:<16} {abs(_x_predicted[0] - 1.0):>11.1e} {_final['train/ic_loss']:>11.1e} "
            f"{run_metrics[_label]['eval/mse_within_training_interval']:>10.1e} "
            f"{run_metrics[_label]['eval/mse_beyond_training_interval']:>10.1e} "
            f"{_final['train/total_loss']:>11.3e}"
        )


@app.cell
def _(config, fig_dir, preds, t_data, x_data):
    pred_figure = create_prediction_comparison_figure(preds, config, t_data, x_data)
    save_figure(pred_figure, fig_dir, "pred_comp")
    pred_figure


@app.cell
def _(config, fig_dir, preds, runs):
    with plt.rc_context(PLOT_STYLE):
        error_figure, _axis = plt.subplots()

        for _label in runs:
            _t, _x_predicted = preds[_label]
            _x_exact = compute_exact_displacement(torch.from_numpy(_t), config.oscillator_params)
            _axis.semilogy(_t, abs(_x_predicted - _x_exact.numpy()), label=_label)

        _axis.axvline(config.training_interval[1], color="C7", linestyle="--", linewidth=0.6)
        _axis.set_xlabel(r"$t$")
        _axis.set_ylabel(r"$|x_\mathrm{pred}(t) - x(t)|$")
        add_legend(_axis)

    save_figure(error_figure, fig_dir, "prediction_error")
    error_figure


@app.function
def create_loss_comparison_figure_multi(
    histories: dict[str, list[dict[str, float]]],
    metric_keys: Sequence[str] = ("train/data_loss", "train/physics_loss"),
    legend_title: str | None = None,
):
    line_styles = ("-", "--", ":", "-.")
    if len(histories) > len(LOSS_COMPARISON_COLORS):
        raise ValueError
    if len(metric_keys) > len(line_styles):
        raise ValueError

    with plt.rc_context(PLOT_STYLE):
        figure, axis = plt.subplots()

        for i, history in enumerate(histories.values()):
            iterations = [entry["iteration"] for entry in history]
            for j, metric_key in enumerate(metric_keys):
                values = [entry[metric_key] for entry in history]
                axis.semilogy(
                    iterations, values, color=LOSS_COMPARISON_COLORS[i], linestyle=line_styles[j]
                )

        for i, label in enumerate(histories):
            axis.plot([], [], color=LOSS_COMPARISON_COLORS[i], linestyle="-", label=label)
        for j, metric_key in enumerate(metric_keys):
            axis.plot(
                [], [], color="0.3", linestyle=line_styles[j],
                label=LOSS_TERM_LABELS.get(metric_key, metric_key),
            )

        axis.grid(axis="y", which="major")
        axis.set_xlabel("Iteration")
        axis.set_ylabel("Loss")
        axis.set_xlim(0, max(history[-1]["iteration"] for history in histories.values()))
        add_legend(axis, title=legend_title)

    return figure


@app.cell
def _(fig_dir, histories):
    combined_loss_figure = create_loss_comparison_figure_multi(histories)
    save_figure(combined_loss_figure, fig_dir, "combined_loss_comparison")
    combined_loss_figure


@app.cell
def _(fig_dir, histories):
    data_loss_figure = create_loss_comparison_figure(histories, "train/data_loss")
    physics_loss_figure = create_loss_comparison_figure(histories, "train/physics_loss")
    save_figure(data_loss_figure, fig_dir, "data_loss_comparison")
    save_figure(physics_loss_figure, fig_dir, "physics_loss_comparison")

    mo.vstack([data_loss_figure, physics_loss_figure])


if __name__ == "__main__":
    app.run()
