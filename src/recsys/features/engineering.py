"""Feature engineering for the recommendation pipeline."""
import pandas as pd


def build_interaction_labels(events: pd.DataFrame) -> pd.DataFrame:
    """Collapse events into unique positive ``(visitor, item)`` pairs."""
    pairs = events[["visitorid", "itemid"]].drop_duplicates().reset_index(drop=True)
    pairs["label"] = 1
    return pairs


def add_item_popularity(pairs: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Attach normalised item popularity as a feature."""
    counts = events["itemid"].value_counts(normalize=True)
    out = pairs.copy()
    out["item_popularity"] = out["itemid"].map(counts).fillna(0.0)
    return out
