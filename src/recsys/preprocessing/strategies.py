"""Concrete preprocessing strategies."""
import pandas as pd
from sklearn.preprocessing import StandardScaler

from recsys.preprocessing.base import Preprocessor


class IdentityPreprocessor(Preprocessor):
    """Return the frame unchanged."""

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ``df`` untouched."""
        return df


class StandardScalerPreprocessor(Preprocessor):
    """Standard-scale selected numeric columns."""

    def __init__(self, columns: list[str]) -> None:
        """Store target columns."""
        self.columns = columns

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale ``self.columns`` to zero mean / unit variance."""
        out = df.copy()
        out[self.columns] = StandardScaler().fit_transform(out[self.columns])
        return out
