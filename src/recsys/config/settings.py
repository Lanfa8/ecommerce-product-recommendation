"""Application settings loaded from environment / .env."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the recommendation pipeline."""

    model_config = SettingsConfigDict(env_prefix="RECSYS_", env_file=".env")

    data_dir: Path = Path("./data")
    models_dir: Path = Path("./models")
    mlflow_tracking_uri: str = "http://localhost:5000"
    seed: int = 42
    min_interactions: int = 5
    negative_ratio: int = 4


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
