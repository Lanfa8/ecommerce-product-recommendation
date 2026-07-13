"""DVC stage: build labelled pairs with negatives and features."""
from pathlib import Path

import pandas as pd
import yaml
from recsys.config.settings import get_settings
from recsys.features.engineering import add_item_popularity, build_interaction_labels
from recsys.features.negative_sampling import sample_negatives


def _build_split(name: str, events: pd.DataFrame, ratio: int, seed: int, out: Path) -> None:
    """Build and persist labelled features for one split."""
    positives = build_interaction_labels(events)
    negatives = sample_negatives(positives, events["itemid"].unique(), ratio, seed)
    pairs = pd.concat([positives, negatives], ignore_index=True)
    pairs = add_item_popularity(pairs, events)
    pairs.to_parquet(out / f"{name}.parquet")


def main() -> None:
    """Produce feature parquet files for train and val."""
    params = yaml.safe_load(Path("params.yaml").read_text())
    settings = get_settings()
    processed = settings.data_dir / "processed"
    out = settings.data_dir / "features"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val"):
        events = pd.read_parquet(processed / f"{name}.parquet")
        _build_split(name, events, params["sampling"]["negative_ratio"], settings.seed, out)


if __name__ == "__main__":
    main()
