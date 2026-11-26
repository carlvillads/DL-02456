import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import matplotlib.pyplot as plt
    import mlflow
    import torch

    from dl_02456.models import build_model
    from dl_02456.oscillator.config import OscillatorConfig
    from dl_02456.oscillator.data import (
        compute_exact_displacement,
        generate_collocation_times,
        generate_training_data,
    )
    from dl_02456.oscillator.losses import (
        combined_loss,
        combined_loss_autograd,
    )
    from dl_02456.oscillator.plotting import (
        create_prediction_comparison_figure,
        save_figure,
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
def _(mo):
    mo.md(r"""
    for the string formatting:
    [https://docs.python.org/3/library/string.html#formatspec](https://docs.python.org/3/library/string.html#formatspec)
    """)


@app.cell
def _():
    config = OscillatorConfig.load("task_2_6_analytical_lbfgs")
    fig_dir = ROOT_DIR.joinpath("figures", "task_2_6")

    torch.manual_seed(config.seed)
    t_data, x_data = generate_training_data(
        config.point_count,
        config.training_interval,
        config.oscillator_params,
        config.sampling_method,
        config.seed,
    )
    model = build_model(config)
    t_colloc = generate_collocation_times(config.collocation_point_count, config.inference_interval)
    return config, fig_dir, model, t_colloc, t_data, x_data


@app.cell
def _(config, model, t_colloc, t_data, x_data):
    with torch.no_grad():
        loss_analytical, grad_analytical = combined_loss(
            model,
            t_data,
            x_data,
            t_colloc,
            config.oscillator_params,
            config.lambda_phys,
            config.lambda_ic,
        )

    loss_autograd, grad_autograd = combined_loss_autograd(
        model,
        t_data,
        x_data,
        t_colloc,
        config.oscillator_params,
        config.lambda_phys,
        config.lambda_ic,
    )
    return grad_analytical, grad_autograd, loss_analytical, loss_autograd


@app.cell
def _(grad_analytical, grad_autograd, loss_analytical, loss_autograd):
    print("At initialisation:")
    print(f"\tloss, analytical: {loss_analytical.item()}")
    print(f"\tloss, autograd:   {loss_autograd.item()}\n")
    print("They are identical:", loss_analytical.item() == loss_autograd.item(), "\n")

    for _name in ("W1", "b1", "W2", "b2"):
        _analytical = getattr(grad_analytical, _name)
        _autograd = getattr(grad_autograd, _name)
        _relative_error = ((_analytical - _autograd).norm() / _autograd.norm()).item()
        print(f"{_name}: {_relative_error}")


@app.cell
def _():
    histories = {}
    predictions = {}
    run_metrics = {}

    for _optimizer in ("lbfgs", "adam"):
        for _method in ("analytical", "autograd"):
            _run_id = find_latest_run_id(
                "dampened_oscillator_gradient_methods", f"task_2_6_{_optimizer}_{_method}"
            )
            histories[(_optimizer, _method)] = load_logged_history(_run_id)
            predictions[(_optimizer, _method)] = load_logged_predictions(_run_id)
            run_metrics[(_optimizer, _method)] = mlflow.get_run(_run_id).data.metrics
    return histories, predictions, run_metrics


@app.cell
def _(histories, run_metrics):
    print(
        f"{'optimizer':<10} {'method':<11} {'final loss':>11} {'MSE t<0.5':>10} {'MSE t>0.5':>10} {'time [s]':>9}"
    )
    print("-" * 66)

    for _optimizer in ("lbfgs", "adam"):
        for _method in ("analytical", "autograd"):
            _final_loss = histories[(_optimizer, _method)][-1]["train/total_loss"]
            _metrics = run_metrics[(_optimizer, _method)]
            print(
                f"{_optimizer:<10} {_method:<11} {_final_loss:>11} {_metrics['eval/mse_within_training_interval']:>10} {_metrics['eval/mse_beyond_training_interval']:>10} {_metrics['train/duration_seconds']:>9.1f}"
            )


@app.cell
def _(histories):
    for _optimizer in ("lbfgs", "adam"):
        _history_analytical = histories[(_optimizer, "analytical")]
        _history_autograd = histories[(_optimizer, "autograd")]
        _iterations_analytical = [_entry["iteration"] for _entry in _history_analytical]
        _iterations_autograd = [_entry["iteration"] for _entry in _history_autograd]
        assert _iterations_analytical == _iterations_autograd, (
            "the runs logged different iterations"
        )

        print(f"\n{_optimizer}")
        print(f"\t{'iteration':>9} {'analytical':>12} {'autograd':>12} {'rel. diff.':>10}")
        _step = max(1, len(_history_analytical) // 10)
        for _index in range(0, len(_history_analytical), _step):
            _loss_a = _history_analytical[_index]["train/total_loss"]
            _loss_b = _history_autograd[_index]["train/total_loss"]
            print(
                f"\t{_iterations_analytical[_index]:>9} {_loss_a:>12.4e} {_loss_b:>12.4e} {abs(_loss_a - _loss_b) / _loss_b:>10.1e}"
            )


@app.cell
def _(fig_dir, histories):
    with plt.rc_context(PLOT_STYLE):
        loss_difference_figure, _axis = plt.subplots()

        for _optimizer in ("lbfgs", "adam"):
            _history_analytical = histories[(_optimizer, "analytical")]
            _history_autograd = histories[(_optimizer, "autograd")]
            _iterations = [_entry["iteration"] for _entry in _history_analytical]
            _relative_differences = [
                abs(_a["train/total_loss"] - _b["train/total_loss"]) / _b["train/total_loss"]
                for _a, _b in zip(_history_analytical, _history_autograd)
            ]
            _axis.semilogy(_iterations, _relative_differences, linewidth=1.0, label=_optimizer)

        _axis.set_xlabel("Iteration")
        _axis.set_ylabel(
            r"$|\mathcal{L}_\mathrm{analytical} - \mathcal{L}_\mathrm{autograd}| \,/\, \mathcal{L}_\mathrm{autograd}$"
        )
        _axis.legend()

    save_figure(loss_difference_figure, fig_dir, "relative_loss_difference")
    loss_difference_figure


@app.cell
def _(config, fig_dir, predictions, t_data, x_data):
    lbfgs_prediction_figure = create_prediction_comparison_figure(
        {_method: predictions[("lbfgs", _method)] for _method in ("analytical", "autograd")},
        config,
        t_data,
        x_data,
    )
    save_figure(lbfgs_prediction_figure, fig_dir, "lbfgs_prediction")
    lbfgs_prediction_figure


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
