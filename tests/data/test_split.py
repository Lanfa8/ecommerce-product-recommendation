import pandas as pd
from recsys.data.split import temporal_split


def test_temporal_split_is_ordered_by_time():
    df = pd.DataFrame({"timestamp": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
    train, val, test = temporal_split(df, val_frac=0.2, test_frac=0.2)
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
    assert len(train) == 6 and len(val) == 2 and len(test) == 2


def test_temporal_split_sorts_unsorted_input():
    df = pd.DataFrame({"timestamp": [5, 3, 1, 4, 2]})
    train, val, test = temporal_split(df, val_frac=0.2, test_frac=0.2)
    assert set(train["timestamp"]) == {1, 2, 3}
    assert set(val["timestamp"]) == {4}
    assert set(test["timestamp"]) == {5}
    assert train["timestamp"].max() < val["timestamp"].min() < test["timestamp"].min()
