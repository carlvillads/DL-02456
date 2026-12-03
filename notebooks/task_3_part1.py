import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import matplotlib.pyplot as plt
    import torch

    from dl_02456.kinetics.config import KineticConfig
    from dl_02456.kinetics.training import run_single_curve_experiment
    from dl_02456.utils.fig_styling import PLOT_STYLE

    torch.set_default_dtype(torch.float64)


@app.cell
def _():
    config = KineticConfig.load("task_3_test_v1") #change this for config runs
    network, tensors, history, reference = run_single_curve_experiment(config)
    return config, history, network, reference, tensors


@app.cell
def _(network, reference):
    estimated = [value.item() for value in network.rate_constants()]

    print(f"PINN:\n\tK1: {estimated[0]:.4f}\n\tk2: {estimated[1]:.4f}\n\tk3: {estimated[2]:.4f}\n")
    print(f"Reference:\n\tK1: {reference['K1']:.4f}\n\tk2: {reference['k2']:.4f}\n\tk3: {reference['k3']:.4f}")


@app.cell
def _(config, history):
    loss_names = [name for name in history[0] if name.startswith("loss/")]
    adam_row_count = sum(row["phase"] == "adam" for row in history)

    with plt.rc_context(PLOT_STYLE):
        loss_figure, loss_axis = plt.subplots(figsize=(8, 4))
        for name in loss_names:
            loss_axis.semilogy([row[name] for row in history], label=name.removeprefix("loss/"))

        loss_axis.axvline(adam_row_count, color="grey", linestyle="--", label="Adam to L-BFGS")
        loss_axis.set_xlabel(f"Logged step (every {config.log_interval})")
        loss_axis.set_ylabel("Loss")
        loss_axis.legend(loc="lower left")
    loss_figure


@app.cell
def _(network, tensors):
    T, S, S_P = tensors.time_scale, tensors.tissue_scale, tensors.plasma_scale
    dense_time = torch.logspace(-4, 0, 2000).reshape(-1, 1)
    with torch.no_grad():
        plasma, free, bound = network(dense_time)
    minutes = dense_time.squeeze() * T

    with plt.rc_context(PLOT_STYLE):
        curve_figure, (plasma_axis, tissue_axis) = plt.subplots(1, 2, figsize=(12, 4))
        plasma_axis.plot(tensors.plasma_time.squeeze() * T, tensors.plasma_activity.squeeze() * S_P,
                         ".", markersize=3, label="Measured plasma")
        plasma_axis.plot(minutes, plasma.squeeze() * S_P, label="PINN $C_P$")
        plasma_axis.set_xscale("log")
        plasma_axis.set_xlabel("Time [min]")
        plasma_axis.set_ylabel("Activity [kBq/mL]")
        plasma_axis.legend()

        tissue_axis.plot(tensors.frame_time.squeeze() * T, tensors.measured_activity.squeeze() * S,
                         "o", markersize=4, label="Measured $C_m$")
        tissue_axis.plot(minutes, free.squeeze() * S, label="PINN $C_F$")
        tissue_axis.plot(minutes, bound.squeeze() * S, label="PINN $C_B$")
        tissue_axis.plot(minutes, (free + bound).squeeze() * S, label="PINN $C_F + C_B$")
        tissue_axis.set_xlabel("Time [min]") #consider making time axis shorter 
        tissue_axis.legend()
    # plt.savefig("fit_curves.pdf", dpi=600)
    curve_figure

    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
