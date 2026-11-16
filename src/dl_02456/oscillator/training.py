"""Oscillator trainnig functions."""

from collections.abc import Callable

import torch
from tqdm import tqdm

from dl_02456.models import TrajectoryModel
from dl_02456.oscillator.config import OscillatorConfig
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


def train(
    model: TrajectoryModel,
    training_times: torch.Tensor,
    training_displacements: torch.Tensor,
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
        residual = model(training_times) - training_displacements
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
