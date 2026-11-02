from pathlib import Path

import yaml


def load_config(c_file: str) -> dict:
    """Load a YAML file as a dict."""
    c_path = Path(c_file)
    if not c_path.is_absolute() or not c_path.exists():
        config_path = Path(__file__).parent.joinpath(c_file)
    else:
        config_path = c_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")

    with open(config_path) as file:
        config = yaml.safe_load(file)
    return config
