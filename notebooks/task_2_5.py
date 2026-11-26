import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import statistics

    import marimo as mo
    import mlflow
    import torch

    from dl_02456.models import build_model
    from dl_02456.oscillator.config import OscillatorConfig
    from dl_02456.oscillator.data import generate_collocation_times, generate_training_data
    from dl_02456.oscillator.losses import loss_data, loss_ic, loss_phys
    from dl_02456.oscillator.plotting import (
        create_loss_comparison_figure,
        create_prediction_comparison_figure,
        save_figure,
    )
    from dl_02456.oscillator.training import compute_gradient_norm
    from dl_02456.tracking import find_latest_run_id, load_logged_history, load_logged_predictions

    torch.set_default_dtype(torch.float64)


@app.cell
def _():
    run_labels = {
        "task_2_5_lphys_0": r"$\lambda_\mathrm{phys} = 0$",
        "task_2_5_lphys_1e-6": r"$\lambda_\mathrm{phys} = 10^{-6}$",
        "task_2_5_lphys_1e-5": r"$\lambda_\mathrm{phys} = 10^{-5}$",
        "task_2_5_lphys_1e-4": r"$\lambda_\mathrm{phys} = 10^{-4}$",
        "task_2_5_lphys_1e-3": r"$\lambda_\mathrm{phys} = 10^{-3}$",
        "task_2_5_lphys_1e-2": r"$\lambda_\mathrm{phys} = 10^{-2}$",
        "task_2_5_lphys_1e-1": r"$\lambda_\mathrm{phys} = 10^{-1}$",
        "task_2_5_lphys_1e-2_lic_10": r"$\lambda_\mathrm{phys} = 10^{-2}, \lambda_\mathrm{IC} = 10$",
    }

    config = OscillatorConfig.load("task_2_5_lphys_1e-3")
    fig_dir = mo.notebook_dir().parent / "figures" / "task_2_5"
    return config, fig_dir, run_labels


@app.cell
def _(config):
    b_l_phys = []
    b_l_ic = []

    for _seed in range(20):
        torch.manual_seed(_seed)
        _model = build_model(config)
        _t_data, _x_data = generate_training_data(
            config.point_count,
            config.training_interval,
            config.oscillator_params,
            config.sampling_method,
            _seed,
        )
        _t_colloc = generate_collocation_times(
            config.collocation_point_count,
            config.inference_interval,
            torch.Generator().manual_seed(_seed),
        )

        with torch.no_grad():
            _, _gradient_data = loss_data(_model, _t_data, _x_data)
            _, _gradient_physics = loss_phys(_model, _t_colloc, config.oscillator_params)
            _, _gradient_ic = loss_ic(_model)

        _norm_data = compute_gradient_norm(_gradient_data)
        b_l_phys.append(_norm_data / compute_gradient_norm(_gradient_physics))
        b_l_ic.append(_norm_data / compute_gradient_norm(_gradient_ic))

    mo.vstack(
        [
            mo.md("Gradient balance gives over 20 random inits:"),
            mo.md(
                f"$\\lambda_\\mathrm{{phys}}$ = {statistics.median(b_l_phys):.1e} (median, range {min(b_l_phys):.1e} to {max(b_l_phys):.1e})"
            ),
            mo.md(
                f"$\\lambda_\\mathrm{{IC}}$ = {statistics.median(b_l_ic):.1e} (range {min(b_l_ic):.1e} to {max(b_l_ic):.1e})"
            ),
        ]
    )
    return


@app.cell
def _(run_labels):
    histories = {}
    preds = {}
    run_metrics = {}

    for _run_name, _label in run_labels.items():
        _run_id = find_latest_run_id("dampened_oscillator_regularisation", _run_name)
        histories[_label] = load_logged_history(_run_id)
        preds[_label] = load_logged_predictions(_run_id)
        run_metrics[_label] = mlflow.get_run(_run_id).data.metrics
    return histories, preds, run_metrics


@app.cell
def _(histories, run_metrics):
    result_rows = []
    for _label, _history in histories.items():
        _final = _history[-1]
        result_rows.append(
            {
                "run": _label,
                "mse_t_below_0.5": run_metrics[_label]["eval/mse_within_training_interval"],
                "mse_t_above_0.5": run_metrics[_label]["eval/mse_beyond_training_interval"],
                "final_data_loss": _final["train/data_loss"],
                "final_physics_loss": _final["train/physics_loss"],
                "final_ic_loss": _final["train/ic_loss"],
                "iterations": _final["iteration"],
            }
        )

    mo.ui.table(result_rows, selection=None)
    return


@app.cell
def _(config, fig_dir, preds):
    # with lambda_IC = 1
    _selected_labels = [
        r"$\lambda_\mathrm{phys} = 0$",
        r"$\lambda_\mathrm{phys} = 10^{-6}$",
        r"$\lambda_\mathrm{phys} = 10^{-3}$",
        r"$\lambda_\mathrm{phys} = 10^{-1}$",
    ]
    _selected_predictions = {}
    for _label in _selected_labels:
        _selected_predictions[_label] = preds[_label]

    _figure = create_prediction_comparison_figure(
        _selected_predictions, config, y_limits=(-1.0, 1.1)
    )
    save_figure(_figure, fig_dir, "weak_and_strong_regularisation")
    _figure
    return


@app.cell
def _(fig_dir, histories):
    _short_histories = {
        "$" + _label.removeprefix(r"$\lambda_\mathrm{phys} = "): _history
        for _label, _history in histories.items()
    }
    _legend_title = r"$\lambda_\mathrm{phys}$"

    _physics_figure = create_loss_comparison_figure(
        _short_histories, "train/physics_loss", legend_title=_legend_title
    )
    _ic_figure = create_loss_comparison_figure(
        _short_histories, "train/ic_loss", legend_title=_legend_title
    )
    save_figure(_physics_figure, fig_dir, "physics_loss_comparison")
    save_figure(_ic_figure, fig_dir, "ic_loss_comparison")

    mo.vstack([_physics_figure, _ic_figure])
    return


@app.cell
def _(config, fig_dir, preds):
    _selected_labels = [
        r"$\lambda_\mathrm{phys} = 10^{-2}$",
        r"$\lambda_\mathrm{phys} = 10^{-2}, \lambda_\mathrm{IC} = 10$",
    ]
    _selected_predictions = {}
    for _label in _selected_labels:
        _selected_predictions[_label] = preds[_label]

    _figure = create_prediction_comparison_figure(
        _selected_predictions, config, y_limits=(-1.0, 1.1)
    )
    save_figure(_figure, fig_dir, "strong_regularisation_with_larger_lambda_ic")
    _figure
    return


if __name__ == "__main__":
    app.run()
