from unittest.mock import MagicMock, call

import pandas as pd
import pytest

from scripts.register_model import MODEL_NAME, promote_best


def test_promote_best_registers_and_promotes_top_run(monkeypatch):
    runs = pd.DataFrame(
        {"run_id": ["best-run", "worse-run"], "metrics.roc_auc": [0.9, 0.5]}
    )
    mock_set_uri = MagicMock()
    mock_search_runs = MagicMock(return_value=runs)
    mock_register_model = MagicMock(return_value=MagicMock(version="1"))
    mock_client_instance = MagicMock()
    mock_client_cls = MagicMock(return_value=mock_client_instance)

    monkeypatch.setattr("scripts.register_model.mlflow.set_tracking_uri", mock_set_uri)
    monkeypatch.setattr("scripts.register_model.mlflow.search_runs", mock_search_runs)
    monkeypatch.setattr("scripts.register_model.mlflow.register_model", mock_register_model)
    monkeypatch.setattr("scripts.register_model.MlflowClient", mock_client_cls)
    monkeypatch.setattr(
        "scripts.register_model.get_settings", lambda: MagicMock(mlflow_tracking_uri="mock://uri")
    )

    version = promote_best()

    mock_search_runs.assert_called_once_with(
        filter_string="tags.mlflow.runName = 'ncf'", order_by=["metrics.roc_auc DESC"]
    )
    mock_register_model.assert_called_once_with("runs:/best-run/model", MODEL_NAME)
    assert mock_client_instance.transition_model_version_stage.call_args_list == [
        call(MODEL_NAME, "1", "Staging"),
        call(MODEL_NAME, "1", "Production"),
    ]
    assert version == "1"


def test_promote_best_raises_clear_error_when_no_runs(monkeypatch):
    monkeypatch.setattr("scripts.register_model.mlflow.set_tracking_uri", MagicMock())
    monkeypatch.setattr(
        "scripts.register_model.mlflow.search_runs", MagicMock(return_value=pd.DataFrame())
    )
    monkeypatch.setattr("scripts.register_model.MlflowClient", MagicMock())
    monkeypatch.setattr(
        "scripts.register_model.get_settings", lambda: MagicMock(mlflow_tracking_uri="mock://uri")
    )

    with pytest.raises(RuntimeError, match="no NCF runs found to register"):
        promote_best()
