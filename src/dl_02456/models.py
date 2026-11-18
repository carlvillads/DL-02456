"""Torch models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn

from dl_02456.oscillator.config import OscillatorConfig


@dataclass
class ParameterGradients:
    W1: torch.Tensor
    b1: torch.Tensor
    W2: torch.Tensor
    b2: torch.Tensor

    def __add__(self, other: ParameterGradients) -> ParameterGradients:
        """Add two sets of parameters together parameter by parameter."""
        return ParameterGradients(
            W1=self.W1 + other.W1,
            b1=self.b1 + other.b1,
            W2=self.W2 + other.W2,
            b2=self.b2 + other.b2,
        )

    def __mul__(self, scalar: float) -> ParameterGradients:
        """Multiply all gradients with a scalar."""
        return ParameterGradients(
            W1=scalar * self.W1,
            b1=scalar * self.b1,
            W2=scalar * self.W2,
            b2=scalar * self.b2,
        )

    # makes sure that the multiplication works in multiple scenarios:
    # <https://stackoverflow.com/questions/5181320/under-what-circumstances-are-rmul-called>
    __rmul__ = __mul__


# Use this as the base model for the oscillator models
class TrajectoryModel(nn.Module, ABC):
    """Base class for networks that map times of shape `(N, 1)` to displacements of shape `(N, 1)`."""

    @classmethod
    @abstractmethod
    def from_config(cls, config: OscillatorConfig) -> TrajectoryModel:
        """Construct model from loaded configuration."""

    @abstractmethod
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Return x(t)."""

    def compute_time_derivatives_autograd(
        self, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return x(t), dx/dt and d^2x/dt^2 with autograd."""
        if not t.requires_grad:
            t = t.detach().requires_grad_(True)

        x = self(t)
        dx_dt = torch.autograd.grad(x, t, torch.ones_like(x), create_graph=True)[0]
        d2x_dt2 = torch.autograd.grad(dx_dt, t, torch.ones_like(dx_dt), create_graph=True)[0]

        return x, dx_dt, d2x_dt2


class SingleHiddenLayerNetwork(TrajectoryModel):
    """Network x(t) = W2 tanh(W1 t + b1) + b2."""

    def __init__(self, hidden_unit_count: int):
        super().__init__()
        self.hidden_layer = nn.Linear(1, hidden_unit_count)
        self.output_layer = nn.Linear(hidden_unit_count, 1)
        self.reset_params()

    @classmethod
    def from_config(cls, config: OscillatorConfig) -> SingleHiddenLayerNetwork:
        """Build network from config."""
        return cls(config.hidden_unit_count)

    # The parameters
    # These return the nn.Linear parameters so optimizer, state_dict and saved checkpoints are unaffected.
    @property
    def W1(self) -> nn.Parameter:
        """Hidden layer weights W(1), shape `(H,1)`."""
        return self.hidden_layer.weight

    @property
    def b1(self) -> nn.Parameter:
        """Hidden layer biases b(1), shape `(H,)`."""
        return self.hidden_layer.bias

    @property
    def W2(self) -> nn.Parameter:
        """Output layer weights W(2), shape `(1,H)`."""
        return self.output_layer.weight

    @property
    def b2(self) -> nn.Parameter:
        """Output layer bias b(2), shape `(1,)`."""
        return self.output_layer.bias

    def reset_params(self) -> None:
        """Initialise weights and biases with zeros."""
        for layer in (self.hidden_layer, self.output_layer):
            # Maybe xavier uniform? https://en.wikipedia.org/wiki/Weight_initialization#Glorot_initialization
            nn.init.uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Return x(t)."""
        return self.output_layer(torch.tanh(self.hidden_layer(t)))


# Remember to update when adding more models
MODEL_REGISTRY: dict[str, type[TrajectoryModel]] = {
    "oscillator_single_hidden_layer": SingleHiddenLayerNetwork,
}


def build_model(config: OscillatorConfig) -> TrajectoryModel:
    """Build model requested in the config."""
    if config.model not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {config.model}")
    return MODEL_REGISTRY[config.model].from_config(config)
