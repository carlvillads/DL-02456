"""Loss functions for the oscillator model(s)."""

import torch

from dl_02456.models import ParameterGradients, SingleHiddenLayerNetwork
from dl_02456.oscillator.data import (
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
