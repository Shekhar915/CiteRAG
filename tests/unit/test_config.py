from citerag.core.config import Settings


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.log_level == "INFO"
    assert settings.max_upload_mb == 10


def test_chunk_settings_are_consistent():
    settings = Settings(_env_file=None)
    assert 0 <= settings.chunk_overlap < settings.chunk_size


def test_settings_read_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    settings = Settings(_env_file=None)
    assert settings.gemini_model == "gemini-test"
    assert settings.chunk_size == 500

def test_example_env_lists_every_setting():
    from pathlib import Path

    from citerag.core.config import Settings

    text = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8")
    for name in Settings.model_fields:
        assert f"{name.upper()}=" in text, name


def test_default_overlap_is_smaller_than_chunk_size():
    from citerag.core.config import Settings

    s = Settings(_env_file=None)
    assert s.chunk_overlap < s.chunk_size


def test_default_upload_and_timeout_limits():
    from citerag.core.config import Settings

    s = Settings(_env_file=None)
    assert s.max_upload_mb == 10 and s.llm_timeout_seconds == 60
