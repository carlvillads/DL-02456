"""Kinetics trainnig functions."""

from collections.abc import Callable
from pathlib import Path

import torch

from dl_02456.kinetics.config import KineticConfig
from dl_02456.kinetics.data import SubjectRegionTensors, build_subject_region_tensors, load_subject
from dl_02456.kinetics.losses import compute_losses
from dl_02456.kinetics.ref_fit import fit_reference_model
from dl_02456.models import KineticsNetworkSingleCurve, build_model


def train_single_curve(
    network: KineticsNetworkSingleCurve,
    tensors: SubjectRegionTensors,
    config: KineticConfig,
    optimizer_name: str,
    learning_rate: float,
    iteration_count: int,
    eval: Callable[[KineticsNetworkSingleCurve], dict[str, float]] | None = None,
) -> list[dict[str, float]]:
    """Training for one subvject and setting up network parameters."""
    match optimizer_name.lower():  # someting seems off with the optimizer when called in config
        case "lbfgs":
            optimizer = torch.optim.LBFGS(
                network.parameters(), lr=learning_rate, line_search_fn="strong_wolfe"
            )

        case "adam":
            optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)

        case "sgd":  # added ek for testing config
            optimizer = torch.optim.SGD(network.parameters(), lr=learning_rate)

        case "adamw":
            optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate)

        case _:
            raise ValueError(f"unexpected optimizer_name: '{optimizer_name}'.")

    latest_components: dict[str, float] = {}

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        total_loss, components = compute_losses(network, tensors, config)
        total_loss.backward()
        latest_components.update(components)
        return total_loss

    history = []
    for iteration in range(iteration_count):
        optimizer.step(closure)

        # iteration_count -1 makes sure that the final state is logged as well
        if iteration % config.log_interval == 0 or iteration == iteration_count - 1:
            K1, k2, k3 = network.rate_constants()
            history.append(
                {
                    "phase": optimizer_name,
                    "iteration": iteration,
                    **latest_components,
                    "rate/K1": K1.item(),
                    "rate/k2": k2.item(),
                    "rate/k3": k3.item(),
                    **(eval(network) if eval is not None else {}),  # for task 3.3/L2
                }
            )
    return history


def run_single_curve_experiment(
    config: KineticConfig,
    eval: Callable[[KineticsNetworkSingleCurve], dict[str, float]] | None = None,
):
    """Collect the experiment and run."""
    torch.set_default_dtype(config.dtype)
    torch.manual_seed(config.seed)

    exam = load_subject(Path(config.dataset_dir), config.subject_id)
    tensors = build_subject_region_tensors(
        exam,
        config.region_name,
        config.time_scale,
        config.collocation_point_count,
        config.smallest_collocation_time,
    )
    network = build_model(config)
    history = train_single_curve(
        network, tensors, config, config.optimizer, config.lr, config.iter_count, eval
    )
    if config.lbfgs_iter_count > 0:
        history += train_single_curve(
            network, tensors, config, "lbfgs", 1.0, config.lbfgs_iter_count, eval
        )
    reference = fit_reference_model(exam, config.region_name, blood_vol_frac=config.V_b)

    return network, tensors, history, reference
