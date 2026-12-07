import pytest

from counsel.config import Config, LocalOnlyViolation, assert_loopback


def test_default_config_is_loopback():
    cfg = Config.load({})
    assert cfg.ollama_url == "http://127.0.0.1:11434"


def test_remote_endpoint_is_rejected():
    with pytest.raises(LocalOnlyViolation):
        Config.load({"COUNSEL_OLLAMA_URL": "https://api.openai.com/v1"})


def test_loopback_variants_allowed():
    for url in ("http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"):
        assert assert_loopback(url) == url


def test_huge_context_is_rejected():
    with pytest.raises(ValueError):
        Config.load({"COUNSEL_NUM_CTX": "262144"})
