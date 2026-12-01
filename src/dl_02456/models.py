"""Torch models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Self, overload

import torch
from torch import nn

from dl_02456.kinetics.config import KineticConfig
from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.utils.config import ExperimentConfig


class CustomConfigurablePinnModel[ConfigType: ExperimentConfig](nn.Module, ABC):
    """Base class for all models that we can make based on the ExperimentConfig."""

    # <https://typing.python.org/en/latest/spec/class-compat.html>
    config_type: ClassVar[type[ExperimentConfig]]

    @classmethod
    @abstractmethod
    def from_config(cls, config: ConfigType) -> Self:
        """Construct model from a loaded config."""


@dataclass
class ParameterGradients:
    """Weights and biases setup, addition and multiplication."""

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

    def scale_per_point(self, c: torch.Tensor) -> ParameterGradients:
        """Multiply gradients of n by `c[n]`."""
        return ParameterGradients(
            W1=c.view(-1, 1, 1) * self.W1,  # (N,H,1)
            b1=c.view(-1, 1) * self.b1,  # (N,H)
            W2=c.view(-1, 1, 1) * self.W2,  # (N,1, H)
            b2=c.view(-1, 1) * self.b2,  # (N,1)
        )


# Use this as the base model for the oscillator models
class TrajectoryModel(CustomConfigurablePinnModel[OscillatorConfig]):
    """Base class for networks that map times of shape `(N, 1)` to displacements of shape `(N, 1)`."""

    config_type = OscillatorConfig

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
        self.reset_parameters()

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

    def reset_parameters(self) -> None:
        """Initialise weights and biases with pytorch default for `nn.Linear`."""
        self.hidden_layer.reset_parameters()
        self.output_layer.reset_parameters()

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Return x(t), shape `(N,1)`."""
        f = self.hidden_layer(t)  # pre-activations f = W1 t + b1, shape (N,H)
        h = torch.tanh(f)  # activations, shape (N,H)
        return self.output_layer(h)  # x = W2 h + b2, shape (N,1)

    def compute_activations(
        self, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return h = tanh(f) and its first 3 derivatives in respsect to f."""
        f = self.hidden_layer(t)
        h = torch.tanh(f)  # activation function.
        # `h` is called sigma elsewhere, but ain't nobody got time fo that with all these
        # derivatives.

        # DOUBLE CHECK THESE CACLULATIONS! / checked EK
        dh_df = 1 - h**2
        d2h_df2 = -2 * h * dh_df
        d3h_df3 = -2 * dh_df * (1 - 3 * h**2)
        # ------

        # all of the outputs should have the shape (N,H)
        return h, dh_df, d2h_df2, d3h_df3

    def compute_time_derivatives(
        self, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return x, dx/dt, d2x/dt2."""
        h, dh_df, d2h_df2, d3h_df3 = self.compute_activations(t)
        w1 = self.W1.T  # row vector w1[0,j] = W(1)_j
        w2 = self.W2  # row vector w2[0,j] = W(2)_j

        # DOUBLE CHECK THESE CACLULATIONS! /checked EK
        x = h @ w2.T + self.b2  # x = sum_j W2_j h_j + b2
        dx_dt = (w1 * dh_df) @ w2.T  # x' = sum_j W2_j W1_j h'_j
        d2x_dt2 = (w1**2 * d2h_df2) @ w2.T  # x'' = sum_j W2_j W1_j^2 h''_j
        # --------

        return x, dx_dt, d2x_dt2

    def compute_gradient_table(
        self, t: torch.Tensor
    ) -> tuple[ParameterGradients, ParameterGradients, ParameterGradients]:
        """Return all 3 rows of the gradient table (task 2.3)."""
        h, dh_df, d2h_df2, d3h_df3 = self.compute_activations(t)
        w1 = self.W1.T  # shape (1,H)
        w2 = self.W2  # shape (1,H)
        ones = torch.ones_like(t)  # (N,1)
        zeros = torch.zeros_like(t)  # (N,1)

        # first computed with shape (N, H)
        # unsqueeze -> (N, H, 1) for W1, (N, 1, H) for W2

        # Rows
        # x(t)
        grad_x = ParameterGradients(
            b2=ones,  # 1
            W2=h.unsqueeze(1),  # h_j
            b1=w2 * dh_df,  # W2_j h'_j
            W1=(w2 * dh_df * t).unsqueeze(2),  # W2_j h'_j t
        )

        # x'(t)
        grad_dx_dt = ParameterGradients(
            b2=zeros,  # 0
            W2=(w1 * dh_df).unsqueeze(1),  # W1_j h'_j
            b1=w2 * w1 * d2h_df2,  # W2_j W1_j h''_j
            W1=(w2 * (dh_df + w1 * t * d2h_df2)).unsqueeze(2),  # W2_j (h'_j + W1_j t h''_j)
        )

        # x''(t)
        grad_d2x_dt2 = ParameterGradients(
            b2=zeros,  # 0
            W2=(w1**2 * d2h_df2).unsqueeze(1),  # W1_j^2 h''_j
            b1=w2 * w1**2 * d3h_df3,  # W2_j W1_j^2 h'''_j
            W1=(w2 * (2 * w1 * d2h_df2 + w1**2 * t * d3h_df3)).unsqueeze(
                2
            ),  # W2_j (2 W1_j h''_j + W1_j^2 t h'''_j)
        )
        # if t = 0, dx_dW1_j = 0, ddx_ddW1_j = W2_j*dh_df*b1_j
        return grad_x, grad_dx_dt, grad_d2x_dt2


class HardInitCondNetwork(SingleHiddenLayerNetwork):
    """Network with the initial conditions built in (task 2.7)."""

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Return x~_theta(t)."""
        x_theta = super().forward(t)
        # i dont know if the parenthesis around t**2 are needed, but I kept them just in case
        return 1.0 + (t**2) * x_theta

    def compute_time_derivatives(
        self, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return x~_theta, dx~_theta/dt and d2x~_theta/dt2 from the derivatives of x_theta."""
        x_theta, dx_theta_dt, d2x_theta_dt2 = super().compute_time_derivatives(t)

        # please double check these derivatives
        x_tilde = 1.0 + (t**2) * x_theta
        dx_tilde_dt = t * (2 * x_theta + t * dx_theta_dt)
        d2x_tilde_dt2 = 2 * x_theta + 4 * t * dx_theta_dt + (t**2) * d2x_theta_dt2

        return x_tilde, dx_tilde_dt, d2x_tilde_dt2

    def compute_gradient_table(
        self, t: torch.Tensor
    ) -> tuple[ParameterGradients, ParameterGradients, ParameterGradients]:
        """Return the gradient table of x~_theta and its time derivatives."""
        grad_xtheta, grad_dxtheta_dt, grad_d2xtheta_dt2 = super().compute_gradient_table(t)

        # i think this is correct as well, but please double check the derivatives if you have time
        grad_x_tilde = grad_xtheta.scale_per_point(t**2)
        grad_dx_tilde_dt = grad_xtheta.scale_per_point(2 * t) + grad_dxtheta_dt.scale_per_point(
            t**2
        )
        grad_d2x_tilde_dt2 = (
            2 * grad_xtheta
            + grad_dxtheta_dt.scale_per_point(4 * t)
            + grad_d2xtheta_dt2.scale_per_point(t**2)
        )

        return grad_x_tilde, grad_dx_tilde_dt, grad_d2x_tilde_dt2


class CompartmentConcentrationNetwork(nn.Module):
    """`tau` -> (c_F, c_B)."""

    def __init__(self, hidden_unit_count: int = 64, hidden_layer_count: int = 3):
        super().__init__()
        input_size = 1
        layers: list[nn.Module] = []

        for _ in range(hidden_layer_count):
            layers += [nn.Linear(input_size, hidden_unit_count), nn.Tanh()]
            input_size = hidden_unit_count
        layers.append(nn.Linear(input_size, 2))
        self.layers = nn.Sequential(*layers)  # we have to unfold the python list for pytorch
        # `(*layers)` unpacks the list and registers the parameters

    def forward(self, scaled_time: torch.Tensor) -> torch.Tensor:
        """c_F(0) = c_B(0) = 0."""
        return scaled_time * self.layers(scaled_time)  # Hard IC


class Irreversible2TissueParameters(nn.Module):
    """K1 [ml/cm3/min], k2, k3 [1/min]."""

    def __init__(
        self,
        initial_rate_constants: tuple[float, float, float] = (0.05, 0.05, 0.05),
        blood_vol_frac: float = 0.05,
        learn_blood_vol: bool = False,
        learn_rate_constants: bool = True,
    ):
        super().__init__()
        self.log_rate_constants = nn.Parameter(
            torch.log(torch.tensor(initial_rate_constants)), requires_grad=learn_rate_constants
        )
        self.learn_blood_vol = learn_blood_vol

        if self.learn_blood_vol:
            self.logit_blood_vol = nn.Parameter(torch.logit(torch.tensor(blood_vol_frac)))
        else:
            self.register_buffer("fixed_blood_vol", torch.tensor(blood_vol_frac))

    def rate_constants(self):  # noqa: D102
        K1, k2, k3 = torch.exp(self.log_rate_constants)
        return K1, k2, k3

    def blood_vol_frac(self):  # noqa: D102
        return torch.sigmoid(self.logit_blood_vol) if self.learn_blood_vol else self.fixed_blood_vol

    def net_influx_rate(self):  # noqa: D102
        K1, k2, k3 = self.rate_constants()
        return K1 * k3 / (k2 + k3)


class KineticsPINN(CustomConfigurablePinnModel[KineticConfig]):
    """Irreversible 2 tissue compartment PINN. time->(c_F, c_B)."""

    config_type = KineticConfig

    def __init__(
        self, network: CompartmentConcentrationNetwork, kinetics: Irreversible2TissueParameters
    ):
        super().__init__()
        self.network = network
        self.kinetics = kinetics

    @classmethod
    def from_config(cls, config: KineticConfig) -> KineticsPINN:
        """Network from config parameters."""
        network = CompartmentConcentrationNetwork(
            config.hidden_unit_count, config.hidden_layer_count
        )
        kinetics = Irreversible2TissueParameters(
            initial_rate_constants=(config.K1, config.k2, config.k3),
            blood_vol_frac=config.V_b,
            learn_rate_constants=config.learn_rate_constants,
            learn_blood_vol=config.learn_blood_vol,
        )

        return cls(network, kinetics)

    def forward(self, scaled_time: torch.Tensor) -> torch.Tensor:
        """Return scaled (c_F, c_B)."""
        return self.network(scaled_time)


# Remember to update when adding more models
MODEL_REGISTRY: dict[str, type[CustomConfigurablePinnModel[Any]]] = {
    "oscillator_single_hidden_layer": SingleHiddenLayerNetwork,
    "oscillator_hard_ic": HardInitCondNetwork,
    "kin_irr_2tissue_cm": KineticsPINN,
}


# the overloads make sure that the type hinting is correct depending on the model.
@overload
def build_model(config: OscillatorConfig) -> TrajectoryModel: ...
@overload
def build_model(config: KineticConfig) -> KineticsPINN: ...
def build_model(config: ExperimentConfig) -> CustomConfigurablePinnModel[Any]:
    """Build model requested in the config."""
    if config.model not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {config.model}")

    model_class = MODEL_REGISTRY[config.model]
    if not isinstance(config, model_class.config_type):
        raise TypeError(
            f"If you want to use the model '{config.model}', it requires '{model_class.config_type.__name__}'. Got '{type(config).__name__}'."
        )
    return model_class.from_config(config)
