"""Shared visitor sampling for bounded ranking evaluation."""
import pandas as pd

MAX_RANKING_VISITORS = 1000


def sample_positive_visitors(positives: pd.DataFrame, seed: int) -> pd.Series:
    """Group positive itemids per visitor and sample up to the ranking-eval cap."""
    grouped = positives.groupby("visitorid")["itemid"].apply(set)
    if len(grouped) > MAX_RANKING_VISITORS:
        grouped = grouped.sample(n=MAX_RANKING_VISITORS, random_state=seed)
    return grouped
