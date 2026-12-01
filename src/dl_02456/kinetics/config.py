"""Configuration for task 3."""

from dataclasses import dataclass

from dl_02456.utils.config import ExperimentConfig

AVAILABLE_SAMPLING_METHODS = {"uniform_grid", "uniform_random"}
AVAILABLE_GRADIENT_METHODS = {"autograd"}  # we don't implement the analytical grads in this one


@dataclass(frozen=True, kw_only=True)
class KineticConfig(ExperimentConfig):
    """Kinetic Configurations."""

    V_b: float  # blood volume, always set to 0.05

    # irreversible 2tcm where k4 = 0 always
    K1: float  # rate constant
    k2: float  # rate constant, back from tissue to plasma
    k3: float  # rate constant, free compartment to bound one

    # data settings
    point_count: int
    collocation_point_count: int
    sampling_method: str
    training_interval: tuple[float, float]
    inference_interval: tuple[float, float]
    eval_resolution: int

    # model settings
    hidden_unit_count: int
    hidden_layer_count: int
    learn_rate_constants: bool
    learn_blood_vol: bool
    lambda_phys: float
    lambda_ic: float
    grad_method: str = "autograd"

    def __post_init__(self) -> None:  # noqa: D105
        super().__post_init__()
        if self.sampling_method not in AVAILABLE_SAMPLING_METHODS:
            raise ValueError(
                f"sampling_method must be one of {sorted(AVAILABLE_SAMPLING_METHODS)}, "
                f"not '{self.sampling_method}'."
            )

        if self.grad_method not in AVAILABLE_GRADIENT_METHODS:
            raise ValueError(
                f"grad_method must be one of {sorted(AVAILABLE_GRADIENT_METHODS)}, "
                f" got '{self.grad_method}'."
            )

        for interval_name in ("training_interval", "inference_interval"):
            lower_bound, upper_bound = getattr(self, interval_name)
            if lower_bound >= upper_bound:
                raise ValueError(f"{interval_name} must satisfy lower bound < upper bound.")

    @property
    def rate_constants(self) -> tuple[float, float, float]:
        """Return `(K1,k2,k3)`."""
        return (self.K1, self.k2, self.k3)
