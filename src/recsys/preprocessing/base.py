"""Strategy interface for feature preprocessing."""
from abc import ABC, abstractmethod

import pandas as pd


class Preprocessor(ABC):
    """A pluggable preprocessing strategy."""

    @abstractmethod
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on and transform the given frame.

        Args:
            df: Input DataFrame to fit and transform.

        Returns:
            Transformed DataFrame.
        """
