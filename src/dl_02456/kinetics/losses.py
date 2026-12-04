"""Loss terms for kinetic models."""

import torch

from dl_02456.kinetics.config import KineticConfig
from dl_02456.kinetics.data import SubjectRegionTensors
from dl_02456.models import KineticsNetworkSingleCurve


def time_derivative(output: torch.Tensor, scaled_time: torch.Tensor) -> torch.Tensor:
    """Gradients."""
    return torch.autograd.grad(output.sum(), scaled_time, create_graph=True)[0]


def compute_losses(
    network: KineticsNetworkSingleCurve, tensors: SubjectRegionTensors, config: KineticConfig
) -> tuple[torch.Tensor, dict[str, float]]:
    """All losses for data tissue, data plasma, physics, initial condition and total."""
    K1, k2, k3 = network.rate_constants()
    T = tensors.time_scale
    ratio = tensors.plasma_tissue_ratio
    C_P, C_F, C_B = network(tensors.frame_time)

    # L_{data,tissue}
    # C_m = V_b * eta * C_P + (1 - V_b) * (C_F + C_B)
    C_P, C_F, C_B = network(tensors.frame_time)
    pred = config.V_b * config.whole_blood_2_plasma_ratio * ratio * C_P + (1 - config.V_b) * (
        C_F + C_B
    )
    # pred = config.V_b * ratio * C_P + (1 - config.V_b) * (C_F + C_B)
    loss_data_tissue = (pred - tensors.measured_activity).pow(2).mean()

    # L_{data,plasma}
    C_P, _, _ = network(tensors.plasma_time)
    loss_data_plasma = (C_P - tensors.plasma_activity).pow(2).mean()

    # L_IC
    # C_F(0) = C_B(0) = 0, C_P(0) = alpha
    C_P, C_F, C_B = network(torch.zeros(1, 1))
    loss_IC = C_F.pow(2).sum() + C_B.pow(2).sum() + (C_P - tensors.initial_plasma).pow(2).sum()

    # L_phys
    scaled_time = tensors.collocation_time.clone().requires_grad_(True)
    C_P, C_F, C_B = network(scaled_time)
    residual_free = time_derivative(C_F, scaled_time) - T * (K1 * ratio * C_P - (k2 + k3) * C_F)
    residual_bound = time_derivative(C_B, scaled_time) - T * k3 * C_F
    residual_plasma = time_derivative(C_P, scaled_time) - T * (k2 * C_F / ratio - K1 * C_P)

    # L_total
    loss_total = (
        loss_data_tissue
        + config.lambda_plasma_data * loss_data_plasma
        + config.lambda_ic * loss_IC
        + config.lambda_plasma_ode * residual_plasma.pow(2).mean()
        + config.lambda_free_ode * residual_free.pow(2).mean()
        + config.lambda_bound_ode * residual_bound.pow(2).mean()
    )

    return loss_total, {
        "loss/total": loss_total.item(),
        "loss/data_tissue": loss_data_tissue.item(),
        "loss/data_plasma": loss_data_plasma.item(),
        "loss/initial_condition": loss_IC.item(),
        "loss/residual_free": residual_free.pow(2).mean().item(),
        "loss/residual_bound": residual_bound.pow(2).mean().item(),
        "loss/residual_plasma": residual_plasma.pow(2).mean().item(),
    }


# Included in `compute_losses`.
# def loss_ic(model: KineticsPINN, tensors: KineticTensors):
#     # we can use the first few time points to estimate an initial value and compare the models first output
#     return ic_loss
