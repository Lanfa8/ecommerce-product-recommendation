"""Negative sampling for implicit-feedback training."""
import numpy as np
import pandas as pd


def sample_negatives(
    positives: pd.DataFrame, all_items: np.ndarray, ratio: int, seed: int
) -> pd.DataFrame:
    """Sample non-interacted items as negatives per visitor."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, int]] = []
    seen = positives.groupby("visitorid")["itemid"].agg(set).to_dict()
    for visitor, count in positives["visitorid"].value_counts().items():
        pool = np.setdiff1d(all_items, list(seen[visitor]), assume_unique=False)
        if len(pool) == 0:
            continue
        draws = rng.choice(pool, size=count * ratio, replace=len(pool) < count * ratio)
        rows.extend({"visitorid": int(visitor), "itemid": int(i), "label": 0} for i in draws)
    return pd.DataFrame(rows, columns=["visitorid", "itemid", "label"])
