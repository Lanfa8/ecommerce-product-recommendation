"""DVC stage: load, filter and temporally split events."""
from pathlib import Path

import yaml
from recsys.config.settings import get_settings
from recsys.data.loaders import filter_sparse, load_events
from recsys.data.split import temporal_split


def main() -> None:
    """Produce processed train/val/test parquet files."""
    params = yaml.safe_load(Path("params.yaml").read_text())
    settings = get_settings()
    events = load_events(settings.data_dir / "events.csv")
    events = filter_sparse(events, params["filter"]["min_interactions"])
    train, val, test = temporal_split(
        events, params["split"]["val_frac"], params["split"]["test_frac"]
    )
    out = settings.data_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out / "train.parquet")
    val.to_parquet(out / "val.parquet")
    test.to_parquet(out / "test.parquet")


if __name__ == "__main__":
    main()
