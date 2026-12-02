"""Experiment configuration functions."""

import typing
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Self

import torch
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3].joinpath("configs")
# just add more options in the future if we need them.
AVAILABLE_PRECISIONS = {"float32": torch.float32, "float64": torch.float64}
AVAILABLE_SAMPLING_METHODS = {"uniform_grid", "uniform_random"}
AVAILABLE_OPTIMIZERS = {"adam", "lbfgs", "adamw", "sgd"}  # added sgd EK


def resolve_config_path(config_file: str | Path) -> Path:
    """Accept a path, a file name in `configs/` or a name without suffix."""
    requested = Path(config_file)
    candidates = [requested, CONFIG_DIR / requested, CONFIG_DIR / f"{requested}.yaml"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(f"No configuration found for '{config_file}'.")


@dataclass(frozen=True, kw_only=True)
class ExperimentConfig:
    """
    Settings shared by every experiment.

    Settings specific to one problem belong in a subclass!.
    """

    run: str
    experiment_name: str
    model: str
    seed: int
    precision: str
    device: str

    optimizer: str
    lr: float
    iter_count: int
    log_interval: int
    # shown as the run description in MLflow. it is not logged as a parameter!
    description: str = ""

    def __post_init__(self) -> None:
        """Convert every field, including subclass fields, to its declared type and then validate."""
        declared_types = typing.get_type_hints(type(self))
        for config_field in fields(self):
            declared_type = declared_types[config_field.name]
            value = getattr(self, config_field.name)
            if declared_type is float:
                value = float(value)
            elif declared_type is int:
                value = int(value)
            elif declared_type == tuple[float, float]:
                value = tuple(float(element) for element in value)
            object.__setattr__(self, config_field.name, value)

        if self.precision not in AVAILABLE_PRECISIONS:
            raise ValueError(
                f"precision must be one of {sorted(AVAILABLE_PRECISIONS)}, not '{self.precision}'."
            )
        if self.optimizer not in AVAILABLE_OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {sorted(AVAILABLE_OPTIMIZERS)}, not '{self.optimizer}'."
            )

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Self:
        """Construct a config from a dict."""
        known_keys = {config_field.name for config_field in fields(cls)}
        unknown_keys = set(values) - known_keys
        if unknown_keys:
            raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown_keys)}")
        return cls(**values)

    @classmethod
    def load(cls, config_file: str | Path) -> Self:
        """Load and validate a YAML configuration as an instance of `cls`."""
        with open(resolve_config_path(config_file)) as file:
            return cls.from_dict(yaml.safe_load(file))

    @property
    def dtype(self) -> torch.dtype:
        """Torch dtype corresponding to `precision`."""
        return AVAILABLE_PRECISIONS[self.precision]

    def as_dict(self) -> dict[str, Any]:
        """Return the fields of a dataclass instance as a new dictionary mapping field names to field values."""
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }
