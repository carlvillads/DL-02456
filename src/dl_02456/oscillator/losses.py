"""Loss functions for the oscillator model(s)."""

import torch

from dl_02456.models import ParameterGradients, SingleHiddenLayerNetwork
from dl_02456.oscillator.data import (
    INITIAL_DISPLACEMENT,
    INITIAL_TIME,
    INITIAL_VELOCITY,
    OscillatorParams,
)


def sum_over_points(c: torch.Tensor, grad: ParameterGradients) -> ParameterGradients:
    """Retun sum_n c_n * grad_n."""
    c = c.flatten()
    # tensordot multiplies along the point axis and sums it away.
    # this should leave each gradient in its parameters shape
    return ParameterGradients(
        W1=torch.tensordot(c, grad.W1, dims=1),
        b1=torch.tensordot(c, grad.b1, dims=1),
        W2=torch.tensordot(c, grad.W2, dims=1),
        b2=torch.tensordot(c, grad.b2, dims=1),
    )


def loss_data(
    model: SingleHiddenLayerNetwork, t_data: torch.Tensor, x_data: torch.Tensor
) -> tuple[torch.Tensor, ParameterGradients]:
    """L_data = (1/N_d) sum_n (x(t_n) - x_n)^2 and it's gradient."""
    # DOUBLE CHECK THESE CALCULATIONS
    x, _, _ = model.compute_time_derivatives(t_data)
    grad_x, _, _ = model.compute_gradient_table(t_data)

    N_d = len(t_data)
    error = x - x_data  # (N_d,1)
    L_data = torch.sum(error**2) / N_d

    # dL_data/dtheta = (2/N_d) sum_n error_n dx(t_n)/dtheta
    grad_L_data = sum_over_points(2 * error / N_d, grad_x)

    return L_data, grad_L_data


def loss_phys(
    model: SingleHiddenLayerNetwork, t_colloc: torch.Tensor, params: OscillatorParams
) -> tuple[torch.Tensor, ParameterGradients]:
    """L_phys = (1/N_c) sum_i r(t_i)^2, with r = m x'' + mu x' + k x, and its gradient."""
    m = params.mass
    mu = params.friction_coeff
    k = params.spring_const

    x, dx_dt, d2x_dt2 = model.compute_time_derivatives(t_colloc)
    grad_x, grad_dx_dt, grad_d2x_dt2 = model.compute_gradient_table(t_colloc)

    # residual of eq. 2 at every collocation point
    N_c = len(t_colloc)
    # DOUBLE CHECK THESE CALCULATIONS
    r = m * d2x_dt2 + mu * dx_dt + k * x
    L_phys = torch.sum(r**2) / N_c

    # dr/dtheta = m dx''/dtheta + mu dx'/dtheta + k dx/dtheta
    grad_r = m * grad_d2x_dt2 + mu * grad_dx_dt + k * grad_x

    # dL_phys/dtheta = (2/N_c) sum_i r_i dr(t_i)/dtheta
    grad_L_phys = sum_over_points(2 * r / N_c, grad_r)

    return L_phys, grad_L_phys


def loss_ic(model: SingleHiddenLayerNetwork) -> tuple[torch.Tensor, ParameterGradients]:
    """L_IC = (x(0) - 1)^2 + (x'(0) - 0)^2, eq. 3, and gradient."""
    t_0 = torch.full((1, 1), INITIAL_TIME, device=model.W2.device)

    x, dx_dt, _ = model.compute_time_derivatives(t_0)
    grad_x, grad_dx_dt, _ = model.compute_gradient_table(t_0)

    error_x = x - INITIAL_DISPLACEMENT
    error_dx_dt = dx_dt - INITIAL_VELOCITY
    L_ic = torch.sum(error_x**2 + error_dx_dt**2)

    # DOUBLECHECK THESE EQUATIONS PLEASE
    # dL_IC/dtheta = 2 (x(0) - 1) dx(0)/dtheta + 2 (x'(0) - 0) dx'(0)/dtheta
    grad_L_ic = sum_over_points(2 * error_x, grad_x) + sum_over_points(2 * error_dx_dt, grad_dx_dt)

    return L_ic, grad_L_ic


def combined_loss(
    model: SingleHiddenLayerNetwork,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    t_colloc: torch.Tensor,
    params: OscillatorParams,
    lambda_phys: float,
    lambda_ic: float,
) -> tuple[torch.Tensor, ParameterGradients]:
    """L = L_data + lambda_phys * L_phys + lambda_IC * L_IC, eq. 7, and gradient."""
    L_data, grad_L_data = loss_data(model, t_data, x_data)
    L_phys, grad_L_phys = loss_phys(model, t_colloc, params)
    L_ic, grad_L_ic = loss_ic(model)

    L_total = L_data + lambda_phys * L_phys + lambda_ic * L_ic
    grad_L_total = grad_L_data + lambda_phys * grad_L_phys + lambda_ic * grad_L_ic

    return L_total, grad_L_total
