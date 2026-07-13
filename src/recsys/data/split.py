"""Time-ordered train/val/test splitting."""
import pandas as pd


def temporal_split(
    df: pd.DataFrame, val_frac: float, test_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows by ascending timestamp to prevent future leakage."""
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    n = len(ordered)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test
    return (
        ordered.iloc[:n_train],
        ordered.iloc[n_train : n_train + n_val],
        ordered.iloc[n_train + n_val :],
    )
