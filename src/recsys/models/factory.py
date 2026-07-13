"""Factory for creating recommender instances by name."""
from typing import Any

from recsys.models.base import BaseRecommender
from recsys.models.baselines import ItemCFRecommender, LogRegRecommender, PopularityRecommender
from recsys.models.ncf import NCFRecommender

_REGISTRY: dict[str, type[BaseRecommender]] = {
    "ncf": NCFRecommender,
    "popularity": PopularityRecommender,
    "itemcf": ItemCFRecommender,
    "logreg": LogRegRecommender,
}


class ModelFactory:
    """Create recommenders from a string key."""

    @staticmethod
    def create(name: str, **kwargs: Any) -> BaseRecommender:
        """Instantiate a recommender by registered name.

        Args:
            name: One of ``ncf``, ``popularity``, ``itemcf``, ``logreg``.
            **kwargs: Forwarded to the recommender constructor.

        Returns:
            A new recommender instance.

        Raises:
            ValueError: If ``name`` is not registered.
        """
        if name not in _REGISTRY:
            raise ValueError(f"unknown model: {name}")
        return _REGISTRY[name](**kwargs)
