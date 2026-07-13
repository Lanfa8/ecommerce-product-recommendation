"""DVC stage: train the configured model and (for NCF) checkpoint it for evaluate.py."""
from pathlib import Path

import torch
import yaml
from recsys.config.settings import get_settings
from recsys.models.ncf import NCFRecommender
from recsys.training.trainer import train_model


def _save_ncf_checkpoint(model: NCFRecommender, path: Path) -> None:
    """Persist NCF weights, hyperparameters, and id maps needed to rebuild the model."""
    hyperparams = {
        "n_visitors": model.n_visitors,
        "n_items": model.n_items,
        "embedding_dim": model.embedding_dim,
        "hidden": model.hidden,
    }
    checkpoint = {
        "state_dict": model.net.state_dict(),
        "hyperparams": hyperparams,
        "visitor2idx": model.visitor2idx,
        "item2idx": model.item2idx,
    }
    torch.save(checkpoint, path)


def main() -> None:
    """Train the model named in configs/experiment.yaml and save its checkpoint."""
    config = yaml.safe_load(Path("configs/experiment.yaml").read_text())
    model_name = config["model"]
    model, _ = train_model(model_name, config)
    settings = get_settings()
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    if model_name == "ncf":
        _save_ncf_checkpoint(model, settings.models_dir / "ncf.pt")


if __name__ == "__main__":
    main()
