from pathlib import Path

import pytest

from scripts.configure_text_reranker import configure


def test_configuration_preserves_existing_lines_and_backs_up_original(tmp_path):
    env = tmp_path / ".env"
    original = b"# original comment\r\nRESEARCH_OTHER=value\r\nRESEARCH_CROSS_ENCODER_PATH=\r\n"
    env.write_bytes(original)
    token = tmp_path / "token"
    token.write_text("fixture_only_token_123456", encoding="utf-8")
    backup = configure(env, token, "http://127.0.0.1:18895")
    assert backup.read_bytes() == original
    assert env.read_bytes().startswith(original)
    assert b"RESEARCH_CROSS_ENCODER_URL=http://127.0.0.1:18895\r\n" in env.read_bytes()
    assert b"RESEARCH_CROSS_ENCODER_TOKEN=fixture_only_token_123456\r\n" in env.read_bytes()


@pytest.mark.parametrize("url", ["https://127.0.0.1", "http://example.com", "http://127.0.0.1/path"])
def test_configuration_refuses_nonlocal_url_without_touching_existing_file(tmp_path, url):
    env = tmp_path / ".env"
    env.write_text("PRESERVE=1\n", encoding="utf-8")
    token = tmp_path / "token"
    token.write_text("fixture_only_token_123456", encoding="utf-8")
    with pytest.raises(ValueError):
        configure(env, token, url)
    assert env.read_text(encoding="utf-8") == "PRESERVE=1\n"
    assert not (tmp_path / "data").exists()


def test_duplicate_existing_keys_are_not_overwritten(tmp_path: Path):
    env = tmp_path / ".env"
    original = "RESEARCH_CROSS_ENCODER_URL=a\nRESEARCH_CROSS_ENCODER_URL=b\n"
    env.write_text(original, encoding="utf-8")
    token = tmp_path / "token"
    token.write_text("fixture_only_token_123456", encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        configure(env, token, "http://127.0.0.1:18895")
    assert env.read_text(encoding="utf-8") == original
