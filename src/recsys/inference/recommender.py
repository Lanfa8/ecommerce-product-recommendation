"""Inference-facing recommendation service."""
from recsys.models.base import BaseRecommender


class RecommendationService:
    """Thin service wrapping a fitted recommender for serving."""

    def __init__(self, model: BaseRecommender) -> None:
        """Store the fitted model.

        Args:
            model: A fitted recommender.
        """
        self._model = model

    def top_n(self, visitor_id: int, n: int) -> list[int]:
        """Return the top ``n`` item ids for a visitor.

        Args:
            visitor_id: Target visitor id.
            n: Number of recommendations.

        Returns:
            Ordered list of recommended item ids.
        """
        return self._model.recommend(visitor_id, k=n)
