import pytest
import torch
from recsys.models.ncf import NCFNet, NCFRecommender


def test_ncf_forward_shape():
    net = NCFNet(n_visitors=5, n_items=7, embedding_dim=4, hidden=(8,))
    visitors = torch.tensor([0, 1, 2])
    items = torch.tensor([3, 4, 5])
    out = net(visitors, items)
    assert out.shape == (3,)
    assert torch.all((out >= 0) & (out <= 1))


def test_recommender_stops_on_patience():
    model = NCFRecommender(n_visitors=3, n_items=4, embedding_dim=4, patience=2, max_epochs=50)
    model._setup()
    model.best_score = 1.0  # nothing will beat this
    stops = [model._should_stop(0.1) for _ in range(3)]
    assert stops[-1] is True


def test_fit_reduces_loss_and_recommend_returns_valid_indices():
    torch.manual_seed(0)
    visitors = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    items = torch.tensor([0, 1, 2, 3, 3, 2, 1, 0])
    labels = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    data = (visitors, items, labels)

    model = NCFRecommender(n_visitors=4, n_items=4, embedding_dim=4, patience=50, max_epochs=1)
    model._setup()
    first_loss = model._train_epoch(data)
    for _ in range(20):
        last_loss = model._train_epoch(data)

    assert first_loss == first_loss  # not NaN
    assert last_loss < first_loss

    recs = model.recommend(visitor_id=0, k=2)
    assert len(recs) == 2
    assert len(set(recs)) == 2
    assert all(0 <= item < 4 for item in recs)


def test_recommend_clamps_k_to_catalog_size():
    model = NCFRecommender(n_visitors=3, n_items=4, embedding_dim=4)
    model._setup()
    recs = model.recommend(visitor_id=0, k=10)
    assert len(recs) == 4
    assert len(set(recs)) == 4
    assert all(0 <= item < 4 for item in recs)


def test_validate_raises_on_single_class_batch():
    model = NCFRecommender(n_visitors=3, n_items=4, embedding_dim=4)
    model._setup()
    visitors = torch.tensor([0, 1, 2])
    items = torch.tensor([0, 1, 2])
    labels = torch.tensor([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="both classes"):
        model._validate((visitors, items, labels))
