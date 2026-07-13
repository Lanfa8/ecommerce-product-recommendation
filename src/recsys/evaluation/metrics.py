"""Ranking and classification metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of relevant items retrieved within the top ``k``."""
    if not relevant:
        return 0.0
    hits = len(set(recommended[:k]) & relevant)
    return hits / len(relevant)


def hit_rate_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """1.0 if any relevant item is in the top ``k`` else 0.0."""
    return 1.0 if set(recommended[:k]) & relevant else 0.0


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Normalised discounted cumulative gain at ``k``."""
    dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(recommended[:k]) if item in relevant)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def classification_metrics(y_true: list[int], y_score: list[float]) -> dict[str, float]:
    """Return ROC-AUC, PR-AUC and F1 for binary scores."""
    preds = [1 if s >= 0.5 else 0 for s in y_score]
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "f1": float(f1_score(y_true, preds)),
    }
