"""Train ALL oscillator models for a specified experiment."""

import argparse

import matplotlib.pyplot as plt
from tqdm import tqdm

from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.train import run_experiment
from dl_02456.utils.config import CONFIG_DIR, resolve_config_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all trainings for all models in a specific experiment."
    )
    parser.add_argument(
        "--experiment",
        required=True,
        type=str,
        help="Name of the experiments to run (experiment_name in the config).",
    )
    parser.add_argument(
        "--show-plots", action="store_true", help="Show plots for after each training as popups."
    )
    return parser.parse_args()


def _find_configs(experiment_name: str) -> list[OscillatorConfig]:
    """Return all configs with the specified experiment name in the config folder."""
    all_config_files = CONFIG_DIR.glob("*.yaml")
    configs = []

    for config_file in all_config_files:
        try:
            config_path = resolve_config_path(config_file)
            config = OscillatorConfig.load(config_path)
        except FileNotFoundError:
            print(f"Error with the config file '{config_file}'")
            continue
        except ValueError as e:
            print(f"Tried to load a config file that probably wasn't a OscillatorConfig: {e}")
            continue

        if config.experiment_name != experiment_name:
            continue

        configs.append(config)
    return configs


def _run_all_experiments(experiment_name: str, show_plots: bool) -> None:
    experiment_configs = _find_configs(experiment_name)
    print(
        f"Found {len(experiment_configs)} matching configs. Running {len(experiment_configs)} training runs..."
    )

    for config in (pbar := tqdm(experiment_configs, desc="Training...")):
        pbar.set_description(f"Training {config.run}")
        run_experiment(config)
        if show_plots:
            plt.show()
        else:
            plt.close()


def main() -> None:
    """Run all experiments with the specified expermiment name."""
    args = _parse_args()
    _run_all_experiments(args.experiment, args.show_plots)
    print("\nFinised all runs.")


if __name__ == "__main__":
    main()
