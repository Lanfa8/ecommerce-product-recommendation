"""Baseline recommenders (stubs; implemented in Task 11)."""
from typing import Any

from recsys.models.base import BaseRecommender


class _StubRecommender(BaseRecommender):
    """Shared placeholder behaviour for baseline stubs."""

    def _setup(self) -> None:
        """Initialise model state (stub)."""

    def _train_epoch(self, train: Any) -> float:
        """Train one epoch and return loss (stub)."""
        return 0.0

    def _validate(self, val: Any) -> float:
        """Return a validation score (stub)."""
        return 0.0

    def _should_stop(self, val_score: float) -> bool:
        """Return True to stop immediately (stub)."""
        return True

    def recommend(self, visitor_id: int, k: int) -> list[int]:
        """Return no recommendations (stub)."""
        return []


class PopularityRecommender(_StubRecommender):
    """Most-popular-item baseline (stub; implemented in Task 11)."""


class ItemCFRecommender(_StubRecommender):
    """Item-based collaborative filtering baseline (stub; implemented in Task 11)."""


class LogRegRecommender(_StubRecommender):
    """Logistic-regression baseline (stub; implemented in Task 11)."""
