"""Serving-time bridge between raw ids and NCF's visitor/item index space."""
from pathlib import Path

import torch

from recsys.inference.recommender import RecommendationService
from recsys.models.ncf import NCFRecommender


def load_ncf_checkpoint(path: Path) -> tuple[NCFRecommender, dict[int, int], dict[int, int]]:
    """Rebuild a fitted NCFRecommender and its id maps from a saved checkpoint.

    Args:
        path: Path to the checkpoint saved by ``scripts/train.py``.

    Returns:
        A tuple of (fitted model, visitor2idx, item2idx).
    """
    checkpoint = torch.load(path, weights_only=False)
    model = NCFRecommender(**checkpoint["hyperparams"])
    model._setup()
    model.net.load_state_dict(checkpoint["state_dict"])
    model.net.eval()
    return model, checkpoint["visitor2idx"], checkpoint["item2idx"]


class NCFServingRecommender:
    """Adapts an index-space NCFRecommender to raw visitor/item ids."""

    def __init__(
        self, model: NCFRecommender, visitor2idx: dict[int, int], idx2item: dict[int, int]
    ) -> None:
        """Store the fitted model and its raw-id <-> index maps."""
        self._model = model
        self._visitor2idx = visitor2idx
        self._idx2item = idx2item

    def recommend(self, visitor_id: int, k: int) -> list[int]:
        """Return top-k raw item ids for a raw visitor id, or [] if unknown.

        Args:
            visitor_id: Raw (unmapped) visitor id.
            k: Number of recommendations.

        Returns:
            Ordered list of raw item ids, empty for a cold-start visitor.
        """
        visitor_idx = self._visitor2idx.get(visitor_id)
        if visitor_idx is None:
            return []
        item_indices = self._model.recommend(visitor_idx, k)
        return [self._idx2item[idx] for idx in item_indices]


def load_ncf_service(path: Path) -> RecommendationService:
    """Load a checkpointed NCF model into a raw-id RecommendationService.

    Args:
        path: Path to the checkpoint saved by ``scripts/train.py``.

    Returns:
        A RecommendationService serving raw visitor ids and raw item ids.
    """
    model, visitor2idx, item2idx = load_ncf_checkpoint(path)
    idx2item = {idx: item for item, idx in item2idx.items()}
    return RecommendationService(NCFServingRecommender(model, visitor2idx, idx2item))
