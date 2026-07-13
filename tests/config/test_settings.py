from recsys.config.settings import Settings


def test_settings_reads_env_prefix(monkeypatch):
    """Test that Settings reads environment variables with RECSYS_ prefix."""
    monkeypatch.setenv("RECSYS_SEED", "7")
    monkeypatch.setenv("RECSYS_MIN_INTERACTIONS", "3")
    settings = Settings()
    assert settings.seed == 7
    assert settings.min_interactions == 3
