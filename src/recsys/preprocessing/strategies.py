"""Concrete preprocessing strategies."""
import pandas as pd
from sklearn.preprocessing import StandardScaler

from recsys.preprocessing.base import Preprocessor


class IdentityPreprocessor(Preprocessor):
    """Return the frame unchanged."""

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ``df`` untouched.

        Args:
            df: Input DataFrame.

        Returns:
            The same DataFrame unchanged.
        """
        return df


class StandardScalerPreprocessor(Preprocessor):
    """Standard-scale selected numeric columns."""

    def __init__(self, columns: list[str]) -> None:
        """Store target columns.

        Args:
            columns: Numeric columns to scale.
        """
        self.columns = columns

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale ``self.columns`` to zero mean / unit variance.

        Args:
            df: Input DataFrame containing columns to scale.

        Returns:
            DataFrame with selected columns scaled.
        """
        out = df.copy()
        out[self.columns] = StandardScaler().fit_transform(out[self.columns])
        return out
