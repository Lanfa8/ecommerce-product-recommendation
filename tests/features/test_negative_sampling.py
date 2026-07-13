import numpy as np
import pandas as pd
from recsys.features.negative_sampling import sample_negatives


def test_sample_negatives_count_and_disjoint():
    positives = pd.DataFrame({"visitorid": [1, 1], "itemid": [10, 11]})
    all_items = np.array([10, 11, 12, 13, 14])
    negs = sample_negatives(positives, all_items, ratio=2, seed=42)
    assert len(negs) == 4  # 2 positives * ratio 2
    assert (negs["label"] == 0).all()
    v1_pos = {10, 11}
    assert not set(negs[negs["visitorid"] == 1]["itemid"]) & v1_pos


def test_sample_negatives_no_collision_all_visitors():
    positives = pd.DataFrame(
        {"visitorid": [1, 1, 2, 2, 3], "itemid": [10, 11, 20, 21, 30]}
    )
    all_items = np.array([10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30, 31, 32, 33, 34])
    negs = sample_negatives(positives, all_items, ratio=2, seed=42)
    assert len(negs) == 10  # 5 positives * ratio 2
    assert (negs["label"] == 0).all()
    v1_pos = {10, 11}
    v2_pos = {20, 21}
    v3_pos = {30}
    assert not set(negs[negs["visitorid"] == 1]["itemid"]) & v1_pos
    assert not set(negs[negs["visitorid"] == 2]["itemid"]) & v2_pos
    assert not set(negs[negs["visitorid"] == 3]["itemid"]) & v3_pos


def test_sample_negatives_deterministic_seed():
    positives = pd.DataFrame({"visitorid": [1, 1], "itemid": [10, 11]})
    all_items = np.array([10, 11, 12, 13, 14])
    negs1 = sample_negatives(positives, all_items, ratio=2, seed=42)
    negs2 = sample_negatives(positives, all_items, ratio=2, seed=42)
    pd.testing.assert_frame_equal(negs1, negs2)


def test_sample_negatives_empty_pool_visitor_skipped():
    positives = pd.DataFrame({"visitorid": [1, 1, 1, 2], "itemid": [10, 11, 12, 10]})
    all_items = np.array([10, 11, 12])
    negs = sample_negatives(positives, all_items, ratio=1, seed=42)
    assert (negs["visitorid"] == 1).sum() == 0
    assert (negs["visitorid"] == 2).sum() == 1
