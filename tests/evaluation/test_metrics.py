"""Ranking and classification metrics tests."""
from recsys.evaluation.metrics import (
    classification_metrics,
    hit_rate_at_k,
    ndcg_at_k,
    recall_at_k,
)


def test_recall_at_k():
    """Test recall@k with hits and misses."""
    assert recall_at_k([1, 2, 3], relevant={2, 9}, k=3) == 0.5


def test_ndcg_perfect_is_one():
    """Test perfect ranking gives NDCG of 1.0."""
    assert abs(ndcg_at_k([5, 6], relevant={5, 6}, k=2) - 1.0) < 1e-9


def test_recall_at_k_empty_relevant():
    """Test recall@k with empty relevant set returns 0.0."""
    assert recall_at_k([1, 2, 3], relevant=set(), k=3) == 0.0


def test_hit_rate_at_k_hit():
    """Test hit_rate@k returns 1.0 when hit found."""
    assert hit_rate_at_k([1, 2, 3], relevant={2}, k=3) == 1.0


def test_hit_rate_at_k_miss():
    """Test hit_rate@k returns 0.0 when no hit found."""
    assert hit_rate_at_k([1, 2, 3], relevant={9}, k=3) == 0.0


def test_classification_metrics_perfect_separation():
    """Test classification_metrics with perfect separation."""
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.2, 0.8, 0.9]
    metrics = classification_metrics(y_true, y_score)

    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert "f1" in metrics
    assert metrics["roc_auc"] == 1.0
    assert metrics["f1"] == 1.0


def test_classification_metrics_has_both_classes():
    """Test classification_metrics with both classes present."""
    y_true = [0, 1]
    y_score = [0.2, 0.8]
    metrics = classification_metrics(y_true, y_score)

    assert isinstance(metrics, dict)
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert "f1" in metrics
