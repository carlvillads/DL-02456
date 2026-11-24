import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import mlflow
    import torch
    import matplotlib.pyplot as plt

    from dl_02456.models import build_model
    from dl_02456.oscillator.config import OscillatorConfig
    from dl_02456.oscillator.data import (
        generate_collocation_times,
        generate_training_data,
    )
    from dl_02456.oscillator.losses import (
        combined_loss,
        combined_loss_autograd,
    )
    from dl_02456.oscillator.plotting import (
        create_loss_comparison_figure,
        create_prediction_comparison_figure,
        save_figure,
    )
    from dl_02456.tracking import (
        ROOT_DIR,
        find_latest_run_id,
        load_logged_history,
        load_logged_predictions,
    )
    from dl_02456.oscillator.data import compute_exact_displacement
    from dl_02456.utils.fig_styling import PLOT_STYLE

    torch.set_default_dtype(torch.float64)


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
    t_colloc = generate_collocation_times(
        config.collocation_point_count, config.inference_interval
    )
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
    return


@app.cell
def _(config, fig_dir, t_data, x_data):
    for _optim in ("lbfgs", "adam"):
        print(f"\nTraining with '{_optim}' optimizer...")
        histories = {}
        preds = {}

        for _method in ("analytical", "autograd"):
            _run_id = find_latest_run_id("dampened_oscillator_gradient_methods", f"task_2_6_{_optim}_{_method}")
            histories[_method] = load_logged_history(_run_id)
            preds[_method] = load_logged_predictions(_run_id)
            _metrics = mlflow.get_run(_run_id).data.metrics
            print(f"\t{_method:<10} final loss {histories[_method][-1]['train/total_loss']}, MSE t < 0.5: {_metrics['eval/mse_within_training_interval']}, MSE t > 0.5: {_metrics['eval/mse_beyond_training_interval']}, time {_metrics['train/duration_seconds']:.1f} s")

        # total loss for both runs
        print(f"\n\t{'iteration':>9} {'analytical':>12} {'autograd':>12} {'rel. diff.':>10}")
        entry_count = len(histories["analytical"])
        for _i in range(0, entry_count, max(1, entry_count // 10)):
            _loss_a = histories["analytical"][_i]["train/total_loss"]
            _loss_b = histories["autograd"][_i]["train/total_loss"]
            _iteration = histories["analytical"][_i]["iteration"]
            print(f"\t{_iteration:>9} {_loss_a:>12.4e} {_loss_b:>12.4e} {abs(_loss_a - _loss_b) / _loss_b:>10.1e}")

        loss_figure = create_loss_comparison_figure(histories, "train/total_loss")
        pred_figure = create_prediction_comparison_figure(preds, config, t_data, x_data)
        save_figure(loss_figure, fig_dir, f"{_optim}_loss")
        save_figure(pred_figure, fig_dir, f"{_optim}_prediction")
    return


if __name__ == "__main__":
    app.run()
