"""Register the best run's model and promote it to Production."""
from recsys.config.settings import get_settings

import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "retailrocket-ncf"


def promote_best(metric: str = "roc_auc") -> str:
    """Register the best run by ``metric`` and move it to Production.

    Args:
        metric: Metric to rank runs by (descending).

    Returns:
        The version string promoted to Production.
    """
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    client = MlflowClient()
    runs = mlflow.search_runs(
        filter_string="tags.mlflow.runName = 'ncf'", order_by=[f"metrics.{metric} DESC"]
    )
    if runs.empty:
        raise RuntimeError("no NCF runs found to register")
    best_run_id = runs.iloc[0]["run_id"]
    version = mlflow.register_model(f"runs:/{best_run_id}/model", MODEL_NAME).version
    client.transition_model_version_stage(MODEL_NAME, version, "Staging")
    client.transition_model_version_stage(MODEL_NAME, version, "Production")
    return version


if __name__ == "__main__":
    print(promote_best())
