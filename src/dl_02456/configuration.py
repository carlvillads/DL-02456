import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TrainingConfiguration:
    experiment_name: str = ""
    run_name: str | None = None
    model_name: str = ""
    model_params: dict[str, Any] = field(default_factory=dict)
    dataset_name: str = ""
    data_root: Path = Path("data")
    batch_size: int = 64
    epoch_count: int = 10
    lr: float = 1e-3
    weight_decay: float = 0.0
    num_workers: int = 4
    seed: int = 660
    checkpoint_dir: Path = Path("checkpoints")
    log_checkpoints_to_mlflow: bool = False

    @classmethod
    def from_file(
        cls, path: str | Path, overwrides: list[str] | None = None
    ) -> "TrainingConfiguration":
        with open(path) as d_stream:
            values: dict[str, Any] = yaml.safe_load(d_stream) or {}
        if overwrides:
            for overwrite in overwrides:
                key, _, raw_value = overwrite.partition("=")
                values[key] = yaml.safe_load(raw_value)
        defaults = {item.name: item.default for item in dataclasses.fields(cls)}
        unknown_fields = set(values) - set(defaults)
        if unknown_fields:
            raise ValueError(f"unknown config fields: {unknown_fields}")
        for key, value in values.items():
            if isinstance(defaults[key], float) and isinstance(value, (int, str)):
                values[key] = float(value)
        return cls(**values)

    def as_flat_dict(self) -> dict[str, Any]:
        flat: dict[str, Any] = {}
        for key, value in dataclasses.asdict(self).items():
            if isinstance(value, dict):
                flat.update({f"{key}.{inner_key}": inner for inner_key, inner in value.items()})
            else:
                flat[key] = value

        return flat
