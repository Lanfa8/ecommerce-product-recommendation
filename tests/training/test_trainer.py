import pandas as pd
import recsys.training.trainer as trainer_module
from recsys.training.trainer import train_model


def _tiny_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "visitorid": [1, 1, 2, 2, 3, 3],
            "itemid": [10, 20, 10, 30, 20, 30],
            "label": [1, 0, 1, 0, 1, 0],
            "item_popularity": [0.5, 0.2, 0.5, 0.1, 0.2, 0.1],
        }
    )


def test_train_model_returns_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_MLFLOW_TRACKING_URI", f"file:{tmp_path}/mlruns")
    monkeypatch.setattr(
        trainer_module, "_load_feature_frames", lambda: (_tiny_frame(), _tiny_frame())
    )
    model, metrics = train_model("popularity", {"k": 5})
    assert "roc_auc" in metrics
    assert model.recommend(visitor_id=999, k=1)


def _ncf_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "visitorid": [1, 1, 2, 2, 3, 3, 4, 4],
            "itemid": [10, 20, 20, 30, 30, 40, 40, 10],
            "label": [1, 0, 1, 0, 1, 0, 1, 0],
            "item_popularity": [0.5, 0.2, 0.4, 0.1, 0.3, 0.1, 0.2, 0.4],
        }
    )


def test_train_model_ncf_maps_indices_back_to_raw_itemids(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_MLFLOW_TRACKING_URI", f"file:{tmp_path}/mlruns")
    monkeypatch.setattr(
        trainer_module, "_load_feature_frames", lambda: (_ncf_frame(), _ncf_frame())
    )
    params = {"embedding_dim": 4, "hidden": [4], "max_epochs": 1, "k": 2, "batch_size": 8}
    model, metrics = train_model("ncf", params)
    for key in ("roc_auc", "recall_at_k", "ndcg_at_k", "hit_rate_at_k"):
        assert key in metrics
    raw_items = set(_ncf_frame()["itemid"])
    recs = trainer_module._recommend_raw(
        "ncf", model, 1, 2, model.visitor2idx, {v: k for k, v in model.item2idx.items()}
    )
    assert recs and set(recs).issubset(raw_items)


def test_build_id_maps_used_to_drop_unseen_val_rows(monkeypatch):
    monkeypatch.setenv("RECSYS_MLFLOW_TRACKING_URI", "file:./mlruns")
    train = _tiny_frame()
    unseen_row = pd.DataFrame(
        {"visitorid": [99], "itemid": [999], "label": [1], "item_popularity": [0.1]}
    )
    val = pd.concat([train, unseen_row], ignore_index=True)
    monkeypatch.setattr(trainer_module, "_load_feature_frames", lambda: (train, val))
    visitor2idx, item2idx = trainer_module._build_id_maps(train)
    remapped = trainer_module._remap_ids(val, visitor2idx, item2idx)
    assert 99 not in remapped["visitorid"].to_numpy()
    assert len(remapped) == len(val) - 1
