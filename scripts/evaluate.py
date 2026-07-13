"""DVC stage: evaluate the trained NCF checkpoint on held-out test positives."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from recsys.config.settings import get_settings
from recsys.evaluation.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k
from recsys.inference.ncf_serving import load_ncf_checkpoint
from recsys.models.ncf import NCFRecommender
from recsys.training.sampling import sample_positive_visitors


def _ranking_suite(
    model: NCFRecommender,
    test_df: pd.DataFrame,
    visitor2idx: dict[int, int],
    idx2item: dict[int, int],
    k: int,
    seed: int,
) -> dict[str, float]:
    """Average recall/ndcg/hit_rate@k over a bounded sample of test-split visitors."""
    known = test_df[test_df["visitorid"].isin(visitor2idx)]
    grouped = sample_positive_visitors(known, seed)
    scores: dict[str, list[float]] = {"recall_at_k": [], "ndcg_at_k": [], "hit_rate_at_k": []}
    for visitor_id, relevant in grouped.items():
        rec_idx = model.recommend(visitor2idx[visitor_id], k)
        recs = [idx2item[idx] for idx in rec_idx]
        scores["recall_at_k"].append(recall_at_k(recs, relevant, k))
        scores["ndcg_at_k"].append(ndcg_at_k(recs, relevant, k))
        scores["hit_rate_at_k"].append(hit_rate_at_k(recs, relevant, k))
    return {name: float(np.mean(vals)) if vals else 0.0 for name, vals in scores.items()}


def main() -> None:
    """Score the trained NCF checkpoint on test-split positives and write metrics.json."""
    settings = get_settings()
    config = yaml.safe_load(Path("configs/experiment.yaml").read_text())
    model, visitor2idx, item2idx = load_ncf_checkpoint(settings.models_dir / "ncf.pt")
    idx2item = {idx: item for item, idx in item2idx.items()}
    test_df = pd.read_parquet(settings.data_dir / "processed" / "test.parquet")
    metrics = _ranking_suite(model, test_df, visitor2idx, idx2item, config["k"], settings.seed)
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
