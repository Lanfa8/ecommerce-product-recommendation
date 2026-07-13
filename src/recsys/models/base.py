"""Base recommender defining the training template method."""
from abc import ABC, abstractmethod
from typing import Any


class BaseRecommender(ABC):
    """Template Method base: subclasses fill the training steps."""

    def __init__(self, max_epochs: int = 20) -> None:
        """Store the epoch budget.

        Args:
            max_epochs: Hard cap on training epochs.
        """
        self.max_epochs = max_epochs

    def fit(self, train: Any, val: Any) -> "BaseRecommender":
        """Run the fixed training skeleton and return self.

        Args:
            train: Training data structure.
            val: Validation data structure.

        Returns:
            The fitted recommender.
        """
        self._setup()
        for _ in range(self.max_epochs):
            self._train_epoch(train)
            score = self._validate(val)
            if self._should_stop(score):
                break
        return self

    @abstractmethod
    def _setup(self) -> None:
        """Initialise model state before training."""

    @abstractmethod
    def _train_epoch(self, train: Any) -> float:
        """Train one epoch and return its loss."""

    @abstractmethod
    def _validate(self, val: Any) -> float:
        """Return a validation score (higher is better)."""

    @abstractmethod
    def _should_stop(self, val_score: float) -> bool:
        """Return True to trigger early stopping."""

    @abstractmethod
    def recommend(self, visitor_id: int, k: int) -> list[int]:
        """Return the top-k recommended item ids for a visitor."""
