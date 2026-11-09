"""Oscillator Datamodule."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class OscillatorParams:
    """Dampened harminic oscillator (eq. 1)."""

    mass: float = 1.0
    friction_coeff: float = 5.0
    spring_const: float = 500.0

    @property
    def dampning_rate(self) -> float:
        r"""`delta`."""
        return self.friction_coeff / (2.0 * self.mass)

    @property
    def nat_freq(self) -> float:
        """Natural frequency, omega_0."""
        return math.sqrt(self.spring_const / self.mass)

    @property
    def dampened_freq(self) -> float:
        """Dampened frequency, omega."""
        discr = self.nat_freq**2 - self.dampning_rate**2

        if discr <= 0.0:
            raise ValueError("closed form solution (eq. 5)")

        return math.sqrt(discr)

    @property
    def phase(self) -> float:
        """Phase aka phi."""
        return math.atan(-self.dampning_rate / self.dampened_freq)

    @property
    def amplitude(self) -> float:
        """A."""
        return 1.0 / (2.0 * math.cos(self.phase))


def compute_actual_displacement(time: torch.Tensor, params: OscillatorParams) -> torch.Tensor:
    """Closed form solution x(t) in eq 5."""  # noqa: D401
    return (
        torch.exp(-params.dampning_rate * time)
        * 2.0
        * params.amplitude
        * torch.cos(params.phase + params.dampened_freq * time)
    )


def generate_training_data(
    point_count: int,
    interval: tuple[float, float],
    seed: int,
    params: OscillatorParams,
    sampling_method: str = "uniform_grid",
) -> tuple[torch.Tensor, torch.Tensor]:
    lower_bound, upper_bound = interval

    if sampling_method == "uniform_grid":
        t = torch.linspace(lower_bound, upper_bound, point_count + 2)[1:-1]
    elif sampling_method == "unform_random":
        random_state = torch.Generator().manual_seed(seed)
        t = lower_bound + (upper_bound - lower_bound) * torch.rand(
            point_count, generator=random_state
        )
        t = torch.sort(t).values
    else:
        raise ValueError(f"unknown sampling method: {sampling_method}.")

    t = t.unsqueeze(1)
    return t, compute_actual_displacement(t, params)


def generate_collation_times(
    point_count: int,
    interval: tuple[float, float],
    random_state: torch.Generator | None = None,
    requires_grad: bool = False,
) -> torch.Tensor:
    lower_bound, upper_bound = interval
    t = lower_bound + (upper_bound - lower_bound) * torch.rand(
        point_count, 1, generator=random_state
    )
    return t.requires_grad(requires_grad)


def generate_eval_times(point_count: int, interval: tuple[float, float]) -> torch.Tensor:
    """Dense grid."""
    return torch.linspace(*interval, point_count).unsqueeze(1)
