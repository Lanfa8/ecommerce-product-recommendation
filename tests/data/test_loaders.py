import pandas as pd
from recsys.data.loaders import filter_sparse


def test_filter_sparse_drops_rare_visitors_and_items():
    df = pd.DataFrame(
        {
            "visitorid": [1, 1, 2, 3, 3, 3],
            "itemid": [10, 10, 10, 20, 20, 20],
        }
    )
    out = filter_sparse(df, min_interactions=2)
    assert set(out["visitorid"]) == {1, 3}
    assert set(out["itemid"]) == {10, 20}


def test_filter_sparse_cascades_until_stable():
    df = pd.DataFrame(
        {
            "visitorid": [1, 1, 1, 2, 2],
            "itemid": [10, 10, 11, 10, 10],
        }
    )
    out = filter_sparse(df, min_interactions=3)
    assert len(out) == 0
