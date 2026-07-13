"""Thin MLflow wrappers used by the trainer."""
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow

from recsys.config.settings import get_settings


@contextmanager
def start_run(name: str) -> Iterator[None]:
    """Point MLflow at the configured tracking URI and start a run."""
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    with mlflow.start_run(run_name=name):
        yield


def log_params(params: dict[str, Any]) -> None:
    """Log a flat dict of hyperparameters to the active run."""
    mlflow.log_params(params)


def log_metrics(metrics: dict[str, float]) -> None:
    """Log a flat dict of metrics to the active run."""
    mlflow.log_metrics(metrics)


def log_model_artifact(path: Path) -> None:
    """Upload a local file under the run's ``model`` artifact path.

    Registration (``runs:/<id>/model``) requires this subpath to exist.
    """
    mlflow.log_artifact(str(path), artifact_path="model")
