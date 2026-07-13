"""Train a recommender on the feature parquets and track it with MLflow."""
import pickle
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from recsys.config.seeds import set_seeds
from recsys.config.settings import get_settings
from recsys.evaluation.metrics import classification_metrics, hit_rate_at_k, ndcg_at_k, recall_at_k
from recsys.models.base import BaseRecommender
from recsys.models.factory import ModelFactory
from recsys.training.mlflow_utils import log_metrics, log_model_artifact, log_params, start_run
from recsys.training.sampling import sample_positive_visitors

_NCF_PARAM_KEYS = {"embedding_dim", "hidden", "lr", "patience", "max_epochs", "batch_size"}


def _load_feature_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the train/val feature parquet files from the configured data dir."""
    features_dir = get_settings().data_dir / "features"
    train = pd.read_parquet(features_dir / "train.parquet")
    val = pd.read_parquet(features_dir / "val.parquet")
    return train, val


def _build_id_maps(train: pd.DataFrame) -> tuple[dict[int, int], dict[int, int]]:
    """Build visitor/item id -> contiguous index maps from the train frame's unique ids."""
    visitor2idx = {visitor: idx for idx, visitor in enumerate(train["visitorid"].unique())}
    item2idx = {item: idx for idx, item in enumerate(train["itemid"].unique())}
    return visitor2idx, item2idx


def _build_model(
    model_name: str, params: dict[str, Any], n_visitors: int, n_items: int
) -> BaseRecommender:
    """Instantiate a model via the factory, wiring NCF's id-map-derived dimensions."""
    if model_name == "ncf":
        kwargs = {key: val for key, val in params.items() if key in _NCF_PARAM_KEYS}
        return ModelFactory.create("ncf", n_visitors=n_visitors, n_items=n_items, **kwargs)
    return ModelFactory.create(model_name)


def _remap_ids(
    frame: pd.DataFrame, visitor2idx: dict[int, int], item2idx: dict[int, int]
) -> pd.DataFrame:
    """Drop rows with visitor/item ids unseen in train and attach their contiguous indices."""
    mask = frame["visitorid"].isin(visitor2idx) & frame["itemid"].isin(item2idx)
    remapped = frame[mask].copy()
    remapped["visitor_idx"] = remapped["visitorid"].map(visitor2idx)
    remapped["item_idx"] = remapped["itemid"].map(item2idx)
    return remapped


def _to_tensors(remapped: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a remapped frame's index/label columns into NCF input tensors."""
    visitors = torch.tensor(remapped["visitor_idx"].to_numpy(), dtype=torch.long)
    items = torch.tensor(remapped["item_idx"].to_numpy(), dtype=torch.long)
    labels = torch.tensor(remapped["label"].to_numpy(), dtype=torch.float)
    return visitors, items, labels


def _prepare_fit_inputs(
    model_name: str, frame: pd.DataFrame, visitor2idx: dict[int, int], item2idx: dict[int, int]
) -> Any:
    """Return NCF tensors for ``ncf``, or the raw frame for baseline models."""
    if model_name == "ncf":
        return _to_tensors(_remap_ids(frame, visitor2idx, item2idx))
    return frame


def _score_val(
    model_name: str, model: BaseRecommender, val_df: pd.DataFrame,
    visitor2idx: dict[int, int], item2idx: dict[int, int],
) -> tuple[list[int], list[float]]:
    """Return (y_true, y_score) on the (already id-filtered) val frame, per model family."""
    if model_name == "ncf":
        visitors, items, labels = _to_tensors(_remap_ids(val_df, visitor2idx, item2idx))
        model.net.eval()
        with torch.no_grad():
            scores = model.net(visitors, items).numpy()
        return labels.numpy().tolist(), scores.tolist()
    if model_name == "logreg":
        scores = model.model.predict_proba(val_df[model.feature_cols])[:, 1]
        return val_df["label"].tolist(), scores.tolist()
    # popularity/itemcf lack calibrated per-pair scores; use item_popularity as a proxy.
    return val_df["label"].tolist(), val_df["item_popularity"].tolist()


def _recommend_raw(
    model_name: str, model: BaseRecommender, visitor_id: int, k: int,
    visitor2idx: dict[int, int], idx2item: dict[int, int],
) -> list[int]:
    """Recommend for a raw visitor id, mapping through NCF's index space if needed."""
    if model_name == "ncf":
        rec_idx = model.recommend(visitor2idx[visitor_id], k)
        return [idx2item[idx] for idx in rec_idx]
    return model.recommend(visitor_id, k)


def _filter_known(
    frame: pd.DataFrame, visitor2idx: dict[int, int], item2idx: dict[int, int]
) -> pd.DataFrame:
    """Keep only rows whose visitor and item were both seen in train (unified population)."""
    mask = frame["visitorid"].isin(visitor2idx) & frame["itemid"].isin(item2idx)
    return frame[mask]


def _ranking_metrics(
    model_name: str, model: BaseRecommender, val_df: pd.DataFrame,
    visitor2idx: dict[int, int], idx2item: dict[int, int], k: int, seed: int,
) -> dict[str, float]:
    """Average recall/ndcg/hit_rate@k over a bounded sample of visitors with a val positive."""
    positives = val_df[val_df["label"] == 1]
    grouped = sample_positive_visitors(positives, seed)
    scores: dict[str, list[float]] = {"recall_at_k": [], "ndcg_at_k": [], "hit_rate_at_k": []}
    for visitor_id, relevant in grouped.items():
        recs = _recommend_raw(model_name, model, visitor_id, k, visitor2idx, idx2item)
        scores["recall_at_k"].append(recall_at_k(recs, relevant, k))
        scores["ndcg_at_k"].append(ndcg_at_k(recs, relevant, k))
        scores["hit_rate_at_k"].append(hit_rate_at_k(recs, relevant, k))
    return {name: float(np.mean(vals)) if vals else 0.0 for name, vals in scores.items()}


def _compute_metrics(
    model_name: str,
    model: BaseRecommender,
    val_df: pd.DataFrame,
    visitor2idx: dict[int, int],
    item2idx: dict[int, int],
    idx2item: dict[int, int],
    params: dict[str, Any],
) -> dict[str, float]:
    """Combine val classification metrics with sampled ranking metrics."""
    y_true, y_score = _score_val(model_name, model, val_df, visitor2idx, item2idx)
    metrics = classification_metrics(y_true, y_score)
    k = int(params.get("k", 10))
    seed = get_settings().seed
    metrics.update(_ranking_metrics(model_name, model, val_df, visitor2idx, idx2item, k, seed))
    return metrics


def _save_temp_artifact(model: BaseRecommender) -> Path:
    """Pickle the fitted model to a temp file for MLflow artifact logging."""
    path = Path(tempfile.mkdtemp()) / "model.pkl"
    with open(path, "wb") as handle:
        pickle.dump(model, handle)
    return path


def _log_run(model_name: str, params: dict[str, Any], metrics: dict[str, float],
             model: BaseRecommender) -> None:
    """Start an MLflow run and log params, metrics, and a pickled model artifact."""
    with start_run(model_name):
        log_params(params)
        log_metrics(metrics)
        log_model_artifact(_save_temp_artifact(model))


def _attach_id_maps(
    model: BaseRecommender, model_name: str, visitor2idx: dict[int, int], item2idx: dict[int, int]
) -> None:
    """Stash the id maps on the NCF model so callers can persist them alongside weights."""
    if model_name == "ncf":
        model.visitor2idx = visitor2idx
        model.item2idx = item2idx


def train_model(
    model_name: str, params: dict[str, Any]
) -> tuple[BaseRecommender, dict[str, float]]:
    """Fit ``model_name`` on the feature parquets, log to MLflow, and return (model, metrics)."""
    settings = get_settings()
    set_seeds(settings.seed)
    train_df, val_df = _load_feature_frames()
    visitor2idx, item2idx = _build_id_maps(train_df)
    idx2item = {idx: item for item, idx in item2idx.items()}
    model = _build_model(model_name, params, len(visitor2idx), len(item2idx))
    _attach_id_maps(model, model_name, visitor2idx, item2idx)
    fit_train = _prepare_fit_inputs(model_name, train_df, visitor2idx, item2idx)
    fit_val = _prepare_fit_inputs(model_name, val_df, visitor2idx, item2idx)
    model.fit(fit_train, fit_val)
    # Unify the eval population across model families for a fair comparison.
    val_known = _filter_known(val_df, visitor2idx, item2idx)
    metrics = _compute_metrics(
        model_name, model, val_known, visitor2idx, item2idx, idx2item, params
    )
    _log_run(model_name, params, metrics, model)
    return model, metrics
