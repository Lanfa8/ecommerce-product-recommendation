import numpy as np
from recsys.config.seeds import set_seeds


def test_set_seeds_is_deterministic():
    """Test that set_seeds produces deterministic random sequences."""
    set_seeds(42)
    a = np.random.rand(3)
    set_seeds(42)
    b = np.random.rand(3)
    assert np.allclose(a, b)
