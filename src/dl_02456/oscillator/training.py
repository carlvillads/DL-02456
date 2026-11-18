"""Oscillator trainnig functions."""

from collections.abc import Callable

import torch
from tqdm import tqdm

from dl_02456.models import ParameterGradients, SingleHiddenLayerNetwork, TrajectoryModel
from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.oscillator.data import generate_collocation_times
from dl_02456.oscillator.losses import combined_loss, loss_data, loss_ic, loss_phys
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


def train(
    model: SingleHiddenLayerNetwork,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    config: OscillatorConfig,
    log: MetricLogger | None = None,
) -> list[float]:
    """Fit model oscillator model with analytical gradients instead of autograd."""
    params = config.oscillator_params
    t_colloc = generate_collocation_times(
        config.collocation_point_count, config.inference_interval
    ).to(t_data.device)

    optimizer = build_optimizer(model, config)

    @torch.no_grad()
    def closure() -> torch.Tensor:
        L, grad_L = combined_loss(
            model, t_data, x_data, t_colloc, params, config.lambda_phys, config.lambda_ic
        )
        set_gradients(model, grad_L)

        return L

    loss_history = []
    for i in range(config.iter_count):
        L = optimizer.step(closure)
        loss_history.append(L.item())

        if log is not None and i % config.log_interval == 0:
            with torch.no_grad():
                L_data, _ = loss_data(model, t_data, x_data)
                L_phys, _ = loss_phys(model, t_colloc, params)
                L_ic, _ = loss_ic(model)
            metrics = {
                "total_loss": L.item(),
                "data_loss": L_data.item(),
                "physics_loss": L_phys.item(),
                "ic_loss": L_ic.item(),
            }
            log(metrics, i)

    return loss_history


# The old training func
def train_with_autograd(
    model: TrajectoryModel,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    config: OscillatorConfig,
    log: MetricLogger | None = None,
) -> list[float]:
    """Fit model oscillator model."""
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
