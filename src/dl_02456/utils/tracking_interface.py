"""Shortcut to launch MLFlow UI with the local database."""

import sys
from pathlib import Path

from mlflow.cli import cli

_PROJECT_ROOT = CONFIG_DIR = Path(__file__).resolve().parents[3]


def launch() -> None:  # noqa: D103
    db_path = _PROJECT_ROOT.joinpath("mlflow.db")
    # '*sys.argv[1:]' forwards any additional argument-passes to the mlflow cli
    args = ["ui", "--backend-store-uri", f"sqlite:///{db_path.as_posix()}", *sys.argv[1:]]
    cli.main(args=args, prog_name="mlflow")
