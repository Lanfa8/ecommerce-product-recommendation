"""Scikit-learn baseline recommenders compared against the NCF model."""
from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from recsys.models.base import BaseRecommender


class _SinglePassRecommender(BaseRecommender):
    """Shared no-op validation/stop behaviour for one-pass baselines."""

    def _validate(self, val: Any) -> float:
        """Baselines skip real validation; return a constant score."""
        return 0.0

    def _should_stop(self, val_score: float) -> bool:
        """Stop after a single pass; baselines do not iterate over epochs."""
        return True


class PopularityRecommender(_SinglePassRecommender):
    """Most-popular-item baseline; ignores the visitor and ranks items by frequency."""

    def _setup(self) -> None:
        """Reset the popularity ranking before training."""
        self.ranked_items: list[int] = []

    def _train_epoch(self, train: pd.DataFrame) -> float:
        """Rank items in ``train`` by descending interaction frequency."""
        self.ranked_items = train["itemid"].value_counts().index.tolist()
        return 0.0

    def recommend(self, visitor_id: int, k: int) -> list[int]:
        """Return the top-k globally most popular items, ignoring the visitor."""
        return [int(item) for item in self.ranked_items[:k]]


class ItemCFRecommender(_SinglePassRecommender):
    """Item-based collaborative filtering baseline using item-item cosine similarity."""

    def _setup(self) -> None:
        """Reset the fitted similarity state before training."""
        self.item_ids: list[int] = []
        self.item_index: dict[int, int] = {}
        self.similarity: Any = None
        self.visitor_items: dict[int, set[int]] = {}
        self.popular_items: list[int] = []

    def _train_epoch(self, train: pd.DataFrame) -> float:
        """Build the visitor-item matrix and item-item cosine similarity from train."""
        matrix = pd.crosstab(train["visitorid"], train["itemid"])
        self.item_ids = matrix.columns.tolist()
        self.item_index = {item: pos for pos, item in enumerate(self.item_ids)}
        self.similarity = cosine_similarity(matrix.T.to_numpy())
        self.visitor_items = train.groupby("visitorid")["itemid"].apply(set).to_dict()
        self.popular_items = matrix.sum(axis=0).sort_values(ascending=False).index.tolist()
        return 0.0

    def recommend(self, visitor_id: int, k: int) -> list[int]:
        """Rank items by summed similarity to the visitor's known items."""
        seen = self.visitor_items.get(visitor_id, set())
        idx = [self.item_index[item] for item in seen if item in self.item_index]
        if not idx:
            return [int(item) for item in self.popular_items[:k]]
        scores = self.similarity[idx].sum(axis=0)
        ranked = sorted(range(len(self.item_ids)), key=lambda i: scores[i], reverse=True)
        top = [self.item_ids[i] for i in ranked if self.item_ids[i] not in seen]
        return [int(item) for item in top[:k]]


class LogRegRecommender(_SinglePassRecommender):
    """Logistic-regression baseline ranking items by predicted interaction probability."""

    def _setup(self) -> None:
        """Create a fresh logistic regression model before training."""
        self.model = LogisticRegression()
        # Minimal baseline features: raw ids plus normalised item popularity.
        self.feature_cols = ["visitorid", "itemid", "item_popularity"]
        self.candidate_items: list[int] = []
        self.item_popularity: pd.Series = pd.Series(dtype=float)

    def _train_epoch(self, train: pd.DataFrame) -> float:
        """Fit logistic regression on the engineered feature frame."""
        self.model.fit(train[self.feature_cols], train["label"])
        self.item_popularity = train.drop_duplicates("itemid").set_index("itemid")[
            "item_popularity"
        ]
        # Candidate set for recommend: every item seen during training.
        self.candidate_items = train["itemid"].unique().tolist()
        return 0.0

    def recommend(self, visitor_id: int, k: int) -> list[int]:
        """Score candidate items for a visitor and return the top-k by predicted probability."""
        items = self.candidate_items
        popularity = [self.item_popularity.get(item, 0.0) for item in items]
        frame = pd.DataFrame(
            {"visitorid": visitor_id, "itemid": items, "item_popularity": popularity}
        )
        scores = self.model.predict_proba(frame[self.feature_cols])[:, 1]
        order = scores.argsort()[::-1][:k]
        return [int(items[i]) for i in order]
