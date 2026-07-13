"""Tests for preprocessing strategies."""
import pandas as pd
from recsys.preprocessing.strategies import StandardScalerPreprocessor


def test_standard_scaler_zero_mean():
    """Test that StandardScalerPreprocessor scales to zero mean."""
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    out = StandardScalerPreprocessor(columns=["x"]).fit_transform(df)
    assert abs(out["x"].mean()) < 1e-9
