"""Neural collaborative filtering recommender."""
from typing import Any

import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from recsys.models.base import BaseRecommender


class NCFNet(nn.Module):
    """Visitor+item embeddings feeding an MLP with sigmoid output."""

    def __init__(
        self, n_visitors: int, n_items: int, embedding_dim: int, hidden: tuple[int, ...]
    ) -> None:
        """Build embedding tables and the MLP head."""
        super().__init__()
        self.visitor_emb = nn.Embedding(n_visitors, embedding_dim)
        self.item_emb = nn.Embedding(n_items, embedding_dim)
        layers: list[nn.Module] = []
        in_dim = embedding_dim * 2
        for width in hidden:
            layers += [nn.Linear(in_dim, width), nn.ReLU()]
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, visitors: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Return interaction probabilities for visitor/item index tensors."""
        x = torch.cat([self.visitor_emb(visitors), self.item_emb(items)], dim=1)
        return torch.sigmoid(self.mlp(x)).squeeze(1)


class NCFRecommender(BaseRecommender):
    """Neural collaborative filtering recommender with early stopping on val AUC."""

    def __init__(
        self,
        n_visitors: int,
        n_items: int,
        embedding_dim: int = 32,
        hidden: tuple[int, ...] = (64, 32),
        lr: float = 1e-3,
        patience: int = 3,
        max_epochs: int = 20,
        batch_size: int = 1024,
    ) -> None:
        """Store hyperparameters for later network/optimizer construction."""
        super().__init__(max_epochs)
        self.n_visitors = n_visitors
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.hidden = hidden
        self.lr = lr
        self.patience = patience
        self.batch_size = batch_size

    def _setup(self) -> None:
        """Build the network, optimizer, and early-stopping counters."""
        self.net = NCFNet(self.n_visitors, self.n_items, self.embedding_dim, self.hidden)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.loss_fn = nn.BCELoss()
        self.best_score = float("-inf")
        self.no_improve = 0

    def _train_epoch(self, train: Any) -> float:
        """Train one epoch in shuffled mini-batches; return the mean per-batch BCE loss."""
        visitors, items, labels = train
        self.net.train()
        order = torch.randperm(len(labels))
        losses = []
        for start in range(0, len(labels), self.batch_size):
            idx = order[start : start + self.batch_size]
            self.optimizer.zero_grad()
            loss = self.loss_fn(self.net(visitors[idx], items[idx]), labels[idx])
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())
        return sum(losses) / len(losses)

    def _validate(self, val: Any) -> float:
        """Compute validation AUC with the net in eval mode."""
        visitors, items, labels = val
        if labels.unique().numel() < 2:
            raise ValueError("validation batch must contain both classes to compute AUC")
        self.net.eval()
        with torch.no_grad():
            preds = self.net(visitors, items)
        self.net.train()
        return roc_auc_score(labels.numpy(), preds.numpy())

    def _should_stop(self, val_score: float) -> bool:
        """Track the best val AUC and signal a stop once patience is exhausted."""
        if val_score > self.best_score:
            self.best_score = val_score
            self.no_improve = 0
        else:
            self.no_improve += 1
        return self.no_improve >= self.patience

    def recommend(self, visitor_id: int, k: int) -> list[int]:
        """Score every item for a visitor and return the top-k item indices."""
        k = min(k, self.n_items)
        items = torch.arange(self.n_items, dtype=torch.long)
        visitors = torch.full((self.n_items,), visitor_id, dtype=torch.long)
        self.net.eval()
        with torch.no_grad():
            scores = self.net(visitors, items)
        self.net.train()
        top_k = torch.topk(scores, k).indices
        return top_k.tolist()
