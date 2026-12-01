"""Configuration for task 3."""

from dataclasses import dataclass

from dl_02456.utils.config import AVAILABLE_OPTIMIZERS, ExperimentConfig

AVAILABLE_SAMPLING_METHODS = {"uniform_grid", "uniform_random"}
AVAILABLE_GRADIENT_METHODS = {"autograd"}  # we don't implement the analytical grads in this one


@dataclass(frozen=True, kw_only=True)
class KineticConfig(ExperimentConfig):
    """PIIN. Measured TAC to C_P, C_F, C_B."""

    # dataset
    dataset_dir: str
    subject_id: str
    region_name: str

    # signal model
    V_b: float  # blood volume, always set to 0.05
    whole_blood_2_plasma_ratio: float

    # time 'n' input represenaion
    time_scale: float  # T [min] t=0 at injection
    time_offset: float  # t0 [min] of logarithmic timne feature
    collocation_point_count: int
    smallest_collocation_time: float  # [min]

    # network
    hidden_unit_count: int
    hidden_layer_count: int

    # losses
    lambda_ic: float
    lambda_plasma_data: float
    lambda_plasma_ode: float
    lambda_free_ode: float
    lambda_bound_ode: float

    # optimization
    iter_count: int

    def __post_init__(self) -> None:  # noqa: D105
        super().__post_init__()
        object.__setattr__(self, "eval_region_names", tuple(self.eval_region_names))

        if self.optimizer not in AVAILABLE_OPTIMIZERS:
            raise ValueError(
                f"Unknown optimizer '{self.optimizer}'. Must be one of: {AVAILABLE_OPTIMIZERS}."
            )

    @property
    def rate_constants(self) -> tuple[float, float, float]:
        """Return `(K1,k2,k3)`."""
        return (self.K1, self.k2, self.k3)
