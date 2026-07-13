import pandas as pd
from recsys.features.engineering import add_item_popularity, build_interaction_labels


def test_build_interaction_labels_dedupes_positives():
    events = pd.DataFrame(
        {
            "visitorid": [1, 1, 2],
            "itemid": [10, 10, 20],
            "event": ["view", "addtocart", "view"],
        }
    )
    pairs = build_interaction_labels(events)
    assert len(pairs) == 2
    assert (pairs["label"] == 1).all()


def test_build_interaction_labels_same_pair_different_events_collapses():
    events = pd.DataFrame(
        {
            "visitorid": [1, 1, 1],
            "itemid": [10, 10, 10],
            "event": ["view", "addtocart", "purchase"],
        }
    )
    pairs = build_interaction_labels(events)
    assert len(pairs) == 1
    assert pairs.iloc[0]["visitorid"] == 1
    assert pairs.iloc[0]["itemid"] == 10
    assert pairs.iloc[0]["label"] == 1


def test_build_interaction_labels_multiple_items_same_visitor():
    events = pd.DataFrame(
        {
            "visitorid": [1, 1, 1],
            "itemid": [10, 11, 12],
            "event": ["view", "addtocart", "view"],
        }
    )
    pairs = build_interaction_labels(events)
    assert len(pairs) == 3
    assert set(pairs["itemid"]) == {10, 11, 12}
    assert (pairs["label"] == 1).all()


def test_add_item_popularity_basic():
    pairs = pd.DataFrame({"visitorid": [1, 2, 3], "itemid": [10, 11, 10]})
    events = pd.DataFrame(
        {
            "visitorid": [1, 1, 2, 3, 3],
            "itemid": [10, 10, 11, 10, 10],
            "event": ["view", "view", "view", "view", "view"],
        }
    )
    result = add_item_popularity(pairs, events)
    assert "item_popularity" in result.columns
    assert result["item_popularity"].iloc[0] == 0.8  # 4 occurrences out of 5 events
    assert result["item_popularity"].iloc[1] == 0.2  # 1 occurrence out of 5 events


def test_add_item_popularity_unknown_item():
    pairs = pd.DataFrame({"visitorid": [1, 2], "itemid": [10, 99]})
    events = pd.DataFrame(
        {
            "visitorid": [1, 1],
            "itemid": [10, 10],
            "event": ["view", "view"],
        }
    )
    result = add_item_popularity(pairs, events)
    assert result[result["itemid"] == 99]["item_popularity"].iloc[0] == 0.0
