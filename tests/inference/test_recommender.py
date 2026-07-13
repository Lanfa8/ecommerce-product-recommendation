"""Tests for the recommendation service."""
import unittest.mock

from recsys.inference.recommender import RecommendationService


class _StubModel:
    """Stub model for testing."""

    def recommend(self, visitor_id: int, k: int) -> list[int]:
        """Return k recommendations."""
        return [visitor_id] * k


def test_service_delegates_to_model() -> None:
    """Test that the service delegates to the model's recommend method."""
    service = RecommendationService(_StubModel())
    assert service.top_n(visitor_id=7, n=3) == [7, 7, 7]


def test_service_calls_model_with_k_keyword() -> None:
    """Test that the service calls model.recommend with k as a keyword argument."""
    mock_model = unittest.mock.MagicMock()
    mock_model.recommend.return_value = [1, 2, 3, 4]

    service = RecommendationService(mock_model)
    result = service.top_n(visitor_id=5, n=4)

    # Verify the result
    assert result == [1, 2, 3, 4]

    # Verify the model was called exactly once with the correct arguments
    mock_model.recommend.assert_called_once_with(5, k=4)
