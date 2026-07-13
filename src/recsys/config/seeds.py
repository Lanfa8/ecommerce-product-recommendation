"""Deterministic seeding across libraries."""
import random

import numpy as np
import torch


def set_seeds(seed: int) -> None:
    """Seed random, numpy and torch for reproducibility.

    Args:
        seed: Seed value applied to all RNGs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
