"""Tests for the NCF checkpoint-backed serving adapter."""
import torch
from recsys.inference.ncf_serving import NCFServingRecommender, load_ncf_service
from recsys.models.ncf import NCFRecommender


def _tiny_model() -> NCFRecommender:
    """Build and initialise a tiny fitted NCFRecommender for tests."""
    model = NCFRecommender(n_visitors=3, n_items=4, embedding_dim=4)
    model._setup()
    return model


def test_recommend_translates_raw_visitor_to_raw_items():
    model = _tiny_model()
    visitor2idx = {1001: 0, 1002: 1, 1003: 2}
    idx2item = {0: 501, 1: 502, 2: 503, 3: 504}
    adapter = NCFServingRecommender(model, visitor2idx, idx2item)

    recs = adapter.recommend(1002, k=2)

    assert len(recs) == 2
    assert set(recs).issubset(idx2item.values())


def test_recommend_returns_empty_for_unknown_visitor():
    model = _tiny_model()
    adapter = NCFServingRecommender(model, {1001: 0}, {0: 501})

    assert adapter.recommend(9999, k=5) == []


def test_load_ncf_service_round_trip(tmp_path):
    model = _tiny_model()
    checkpoint = {
        "state_dict": model.net.state_dict(),
        "hyperparams": {
            "n_visitors": model.n_visitors,
            "n_items": model.n_items,
            "embedding_dim": model.embedding_dim,
            "hidden": model.hidden,
        },
        "visitor2idx": {1001: 0, 1002: 1, 1003: 2},
        "item2idx": {501: 0, 502: 1, 503: 2, 504: 3},
    }
    path = tmp_path / "ncf.pt"
    torch.save(checkpoint, path)

    service = load_ncf_service(path)
    recs = service.top_n(1002, n=2)

    assert len(recs) == 2
    assert set(recs).issubset({501, 502, 503, 504})
