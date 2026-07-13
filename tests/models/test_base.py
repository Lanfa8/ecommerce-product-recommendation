from recsys.models.base import BaseRecommender


class _Dummy(BaseRecommender):
    def _setup(self) -> None:
        self.epochs_run = 0

    def _train_epoch(self, train) -> float:
        self.epochs_run += 1
        return 0.5

    def _validate(self, val) -> float:
        return 1.0 / self.epochs_run

    def _should_stop(self, val_score: float) -> bool:
        return self.epochs_run >= 3

    def recommend(self, visitor_id: int, k: int) -> list[int]:
        return list(range(k))


def test_fit_runs_until_should_stop():
    """Test that fit runs epochs until should_stop returns True."""
    model = _Dummy(max_epochs=100)
    model.fit(train=[], val=[])
    assert model.epochs_run == 3


def test_recommend_returns_k_items():
    """Test that recommend returns exactly k items."""
    model = _Dummy(max_epochs=1)
    assert model.recommend(1, k=5) == [0, 1, 2, 3, 4]
