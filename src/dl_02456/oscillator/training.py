"""Oscillator trainnig functions."""

from collections.abc import Callable

import torch
from tqdm import tqdm

from dl_02456.models import ParameterGradients, SingleHiddenLayerNetwork, TrajectoryModel
from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.oscillator.losses import (
    combined_loss,
    combined_loss_autograd,
    loss_data,
    loss_ic,
    loss_phys,
)
from dl_02456.utils.config import ExperimentConfig

MetricLogger = Callable[[dict[str, float], int], None]


def build_optimizer(model: TrajectoryModel, config: ExperimentConfig) -> torch.optim.Optimizer:
    """Construct optimizer from config."""
    if config.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.lr)
    if config.optimizer == "lbfgs":
        return torch.optim.LBFGS(model.parameters(), lr=config.lr, line_search_fn="strong_wolfe")
    # we can just add more if we want

    raise ValueError(f"Unknown optimizer: {config.optimizer}")


def set_gradients(model: SingleHiddenLayerNetwork, grad_L: ParameterGradients) -> None:
    """Store gradients correctly for pytoch optimizers."""
    model.W1.grad = grad_L.W1
    model.b1.grad = grad_L.b1
    model.W2.grad = grad_L.W2
    model.b2.grad = grad_L.b2


def compute_gradient_norm(grad: ParameterGradients) -> float:
    """Ecludian norm of all parameter gradients."""
    squared_norm = sum(g.pow(2).sum() for g in (grad.W1, grad.b1, grad.W2, grad.b2))
    return torch.sqrt(squared_norm).item()  # returns a number, not a tensor!


@torch.no_grad()  # turn off auto gradient calculations
def compute_training_metrics(
    model: SingleHiddenLayerNetwork,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    t_colloc: torch.Tensor,
    config: OscillatorConfig,
) -> dict[str, float]:
    """Return every loss term and its gradient norm. Evaluated at the current parameters."""
    L_data, grad_L_data = loss_data(model, t_data, x_data)
    L_phys, grad_L_phys = loss_phys(model, t_colloc, config.oscillator_params)
    L_total = L_data + config.lambda_phys * L_phys

    if config.lambda_ic != 0.0:
        L_ic, grad_L_ic = loss_ic(model)
        L_total += config.lambda_ic * L_ic
        return {
            "train/total_loss": L_total.item(),
            "train/data_loss": L_data.item(),
            "train/physics_loss": L_phys.item(),
            "train/ic_loss": L_ic.item(),
            "gradient_norm/data": compute_gradient_norm(grad_L_data),
            "gradient_norm/physics_weighted": config.lambda_phys
            * compute_gradient_norm(grad_L_phys),
            "gradient_norm/ic_weighted": config.lambda_ic * compute_gradient_norm(grad_L_ic),
        }

    return {
        "train/total_loss": L_total.item(),
        "train/data_loss": L_data.item(),
        "train/physics_loss": L_phys.item(),
        "gradient_norm/data": compute_gradient_norm(grad_L_data),
        "gradient_norm/physics_weighted": config.lambda_phys * compute_gradient_norm(grad_L_phys),
    }


def train(
    model: SingleHiddenLayerNetwork,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    t_colloc: torch.Tensor,
    config: OscillatorConfig,
    log: MetricLogger | None = None,
) -> list[dict[str, float]]:
    """Fit model oscillator model with analytical or autograd gradients."""
    params = config.oscillator_params
    optimizer = build_optimizer(model, config)

    @torch.no_grad()
    def closure_analytical() -> torch.Tensor:
        L, grad_L = combined_loss(
            model, t_data, x_data, t_colloc, params, config.lambda_phys, config.lambda_ic
        )
        set_gradients(model, grad_L)

        return L

    def closure_autograd() -> torch.Tensor:
        L, grad_L = combined_loss_autograd(
            model, t_data, x_data, t_colloc, params, config.lambda_phys, config.lambda_ic
        )
        set_gradients(model, grad_L)

        return L

    if config.grad_method == "autograd":
        closure = closure_autograd
    elif config.grad_method == "analytical":
        closure = closure_analytical
    else:
        raise RuntimeError(
            f"Something is wrong with the specified `grad_method`. Got: {config.grad_method}"
        )

    history = []
    for i in tqdm(range(config.iter_count + 1), desc="Training model"):
        # iteration 0 records the initialised network!
        if i > 0:
            optimizer.step(closure)

        if i % config.log_interval == 0 or i == config.iter_count:
            metrics = compute_training_metrics(model, t_data, x_data, t_colloc, config)
            history.append({"iteration": i, **metrics})

            if log is not None:
                log(metrics, i)

    return history


# The old training func
def train_with_autograd(
    model: TrajectoryModel,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    config: OscillatorConfig,
    log: MetricLogger | None = None,
) -> list[float]:
    """**DEPRECATED**"""  # noqa
    if config.lambda_phys != 0.0 or config.lambda_ic != 0.0:
        # TODO: from task 2.3 and onwards
        raise NotImplementedError

    optimizer = build_optimizer(model, config)
    loss_history = []

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        residual = model(t_data) - x_data
        loss = residual.pow(2).mean()
        loss.backward()
        return loss

    loss_history = []
    for iteration in tqdm(range(config.iter_count), desc="Training model"):
        loss = optimizer.step(closure)
        loss_history.append(loss.item())
        if log is not None and iteration % config.log_interval == 0:
            log({"data_loss": loss.item()}, iteration)

    return loss_history
