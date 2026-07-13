import pandas as pd
from recsys.models.baselines import ItemCFRecommender, LogRegRecommender, PopularityRecommender


def test_popularity_recommends_most_frequent():
    """Most-frequent item in train should be recommended, regardless of visitor."""
    events = pd.DataFrame({"visitorid": [1, 2, 3, 4], "itemid": [10, 10, 10, 20]})
    model = PopularityRecommender()
    model.fit(train=events, val=events)
    assert model.recommend(visitor_id=999, k=1) == [10]


def _item_cf_events() -> pd.DataFrame:
    """Fixture where item 10's cosine neighbours are unambiguously 20 > 30 > 40.

    Item columns over visitors [1..5]: 10=[1,1,1,0,0], 20=[0,1,1,0,0],
    30=[0,0,1,0,1], 40=[0,0,0,1,1]. So cos(10,20)=0.816 > cos(10,30)=0.408 >
    cos(10,40)=0; visitor 1 (seen {10}) has 3 unseen candidates, top-1 is 20.
    """
    return pd.DataFrame(
        {
            "visitorid": [1, 2, 2, 3, 3, 3, 4, 5, 5],
            "itemid": [10, 10, 20, 10, 20, 30, 40, 30, 40],
        }
    )


def test_item_cf_ranks_by_similarity():
    """Item-CF should rank unseen items by summed cosine similarity, top-1 first."""
    model = ItemCFRecommender()
    model.fit(train=_item_cf_events(), val=_item_cf_events())
    recs = model.recommend(visitor_id=1, k=2)
    assert len(recs) == 2
    assert all(isinstance(item, int) for item in recs)
    assert recs[0] == 20  # most cosine-similar unseen item to visitor 1's item 10


def test_item_cf_unknown_visitor_falls_back_to_popularity():
    """Item-CF should return the popularity fallback for an unknown visitor."""
    model = ItemCFRecommender()
    model.fit(train=_item_cf_events(), val=_item_cf_events())
    recs = model.recommend(visitor_id=999, k=2)
    assert len(recs) == 2
    assert set(recs).issubset({10, 20, 30, 40})


def test_logreg_fits_and_recommends_k_ids():
    """Logistic-regression baseline should fit on the feature frame and return k ids."""
    features = pd.DataFrame(
        {
            "visitorid": [1, 1, 2, 2, 3, 3],
            "itemid": [10, 20, 10, 30, 20, 30],
            "label": [1, 0, 0, 1, 1, 0],
            "item_popularity": [0.5, 0.2, 0.5, 0.1, 0.2, 0.1],
        }
    )
    model = LogRegRecommender()
    model.fit(train=features, val=features)
    recs = model.recommend(visitor_id=1, k=2)
    assert len(recs) == 2
    assert all(isinstance(item, int) for item in recs)


def test_logreg_unseen_visitor_returns_valid_ids():
    """Logistic-regression baseline should score candidates for an unseen visitor."""
    features = pd.DataFrame(
        {
            "visitorid": [1, 1, 2, 2, 3, 3],
            "itemid": [10, 20, 10, 30, 20, 30],
            "label": [1, 0, 0, 1, 1, 0],
            "item_popularity": [0.5, 0.2, 0.5, 0.1, 0.2, 0.1],
        }
    )
    model = LogRegRecommender()
    model.fit(train=features, val=features)
    recs = model.recommend(visitor_id=999, k=2)
    assert len(recs) == 2
    assert set(recs).issubset({10, 20, 30})
