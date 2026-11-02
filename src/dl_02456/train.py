import argparse
import tempfile
import time
from pathlib import Path

import mlflow
import torch

from dl_02456.tracking import collect_tags, configure_tracking_mlflow
from dl_02456.utils.config import load_config
from dl_02456.utils.devices import select_device

CHECKPOINT_PATH = "checkpoint/model.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    torch.manual_seed(config.seed)
    dtype = config.precision
    device = select_device()
    model = load_model(config.model)
    model.to(device=device, dtype=dtype)

    tracking_uri = configure_tracking_mlflow(config.experiment_name)
    print(f"Tracking URI: {tracking_uri}")
    with mlflow.start_run(run_name=config.run_name) as run:
        mlflow.set_tags(collect_tags(device, dtype))
        mlflow.log_params(config.as_dict())
        mlflow.log_dict(config.as_dict(), "config.yaml")

        def record(metrics: dict[str, float], iteration: int) -> None:
            mlflow.log_metrics(metrics, step=iteration)

        start_time = time.perf_counter()
        final_metrics = train(model, config, device, dtype, record)
        mlflow.log_metric("training_duration_seconds", time.perf_counter() - start_time)

        with tempfile.TemporaryDirectory() as dir:
            checkpoint_path = Path(dir).joinpath(Path(CHECKPOINT_PATH).name)
            save_checkpoint(checkpoint_path, model, config, final_metrics)
            mlflow.log_artifact(str(checkpoint_path), Path(CHECKPOINT_PATH).parent.name)

        evaluation = evaluate(model, config.eval_resolution, device, dtype)
        fig = plot_solution(evaluation)
        if fig is not None:
            mlflow.log_figure(fig, "solution.png")
        print(f"Run {run.info.run_id} finished.")


if __name__ == "__main__":
    main()
