"""Loading and sparsity filtering of RetailRocket events."""
from pathlib import Path

import pandas as pd

_EVENT_COLUMNS = ["timestamp", "visitorid", "event", "itemid"]


def load_events(path: Path) -> pd.DataFrame:
    """Load the events CSV with the columns we use."""
    return pd.read_csv(path, usecols=_EVENT_COLUMNS)


def filter_sparse(df: pd.DataFrame, min_interactions: int) -> pd.DataFrame:
    """Iteratively drop visitors and items below the interaction floor."""
    current = df
    while True:
        v_counts = current["visitorid"].value_counts()
        i_counts = current["itemid"].value_counts()
        keep_v = v_counts[v_counts >= min_interactions].index
        keep_i = i_counts[i_counts >= min_interactions].index
        filtered = current[current["visitorid"].isin(keep_v) & current["itemid"].isin(keep_i)]
        if len(filtered) == len(current):
            return filtered.reset_index(drop=True)
        current = filtered
