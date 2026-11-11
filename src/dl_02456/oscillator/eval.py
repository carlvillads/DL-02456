"""Oscillator evaluation functions."""

from dataclasses import dataclass

import torch

from dl_02456.models import TrajectoryModel
from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.oscillator.data import (
    compute_exact_displacement,
    generate_eval_times,
)


@dataclass
class Evaluation:
    """Prediction and exact solution on a dense grid."""

    ts: torch.Tensor
    prediction: torch.Tensor
    exact: torch.Tensor
    metrics: dict[str, float]


def compute_interval_mse(
    ts: torch.Tensor,
    pred: torch.Tensor,
    reference: torch.Tensor,
    boundary_t: float,
) -> tuple[float, float]:
    """Return MSE before and after `boundary_t`."""
    sq_err = (pred - reference).pow(2).squeeze(1)
    within_interval = ts.squeeze(1) < boundary_t

    return (
        sq_err[within_interval].mean().item(),
        sq_err[~within_interval].mean().item(),
    )


def evaluate(model: TrajectoryModel, config: OscillatorConfig, device: torch.device) -> Evaluation:
    """Evaluate `model` on the inference interval against eq. 5."""
    times = generate_eval_times(config.eval_resolution, config.inference_interval)
    times.to(device)

    with torch.no_grad():
        prediction = model(times)

    exact = compute_exact_displacement(times, config.oscillator_params)
    mse_within, mse_beyond = compute_interval_mse(
        times, prediction, exact, config.training_interval[1]
    )
    return Evaluation(
        times=times.cpu(),
        prediction=prediction.cpu(),
        exact=exact.cpu(),
        metrics={
            "mse_within_training_interval": mse_within,
            "mse_beyond_training_interval": mse_beyond,
        },
    )
