"""Configuration for task 3."""

from dataclasses import dataclass

from dl_02456.utils.config import ExperimentConfig

AVAILABLE_SAMPLING_METHODS = {"uniform_grid", "uniform_random"}
AVAILABLE_GRADIENT_METHODS = {"analytical", "autograd"}


@dataclass(frozen=True, kw_only=True)
class KineticConfig(ExperimentConfig):
    """Kinetic Configurations."""

    # kinetic settings
    C_P: float  # plasma compartment
    C_F: float  # reversible tissue compartment (free)
    C_B: float  # iriversible tissue compartment (bound)
    C_T: float  # general tissue compartment (both CF and CB)
    C_b: float  # total radioactivity concentration in the whole blood
    C_m: float  # Concentration measured by PET concentration (output)

    V_b: float  # blood volume, always set to 0.05

    # irreversibel 2tcm where k4 = 0 always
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
    lambda_phys: float
    lambda_ic: float
    grad_method: str = "analytical"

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
    def oscillator_params(self) -> ...:
        """Return oscillator parameters."""
        return ...(
            mass=self.mass, friction_coeff=self.friction_coeff, spring_const=self.spring_const
        )
