import pytest
from recsys.models.base import BaseRecommender
from recsys.models.factory import ModelFactory


def test_factory_unknown_name_raises():
    """Test that ModelFactory.create raises ValueError for unknown model names."""
    with pytest.raises(ValueError, match="unknown model"):
        ModelFactory.create("nope")


def test_factory_creates_popularity():
    """Test that ModelFactory.create returns a BaseRecommender for popularity."""
    model = ModelFactory.create("popularity")
    assert isinstance(model, BaseRecommender)
