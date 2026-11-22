from types import SimpleNamespace

import pytest

from scripts import prepare_qwen_vl_reranker as download
from scripts import qwen_checkpoint_compat as compat


def test_range_download_resumes_without_replacing_the_existing_prefix(tmp_path, monkeypatch):
    source = b"abcdefg"
    entry = SimpleNamespace(rfilename="model.safetensors", size=len(source))
    path = tmp_path / entry.rfilename
    path.write_bytes(source[:3])
    monkeypatch.setattr(download, "RANGE_BYTES", 2)
    requested = []

    def fake_run(command, **kwargs):
        start, end = map(int, command[command.index("--range") + 1].split("-"))
        requested.append((start, end))
        output = command[command.index("--output") + 1]
        with open(output, "wb") as stream:
            stream.write(source[start : end + 1])
        return SimpleNamespace(returncode=0, stdout="206")

    monkeypatch.setattr(download.subprocess, "run", fake_run)
    download.download_ranges(tmp_path, entry, "https://example.invalid")
    assert path.read_bytes() == source
    assert requested == [(3, 4), (5, 6)]


def test_range_download_rejects_response_that_ignored_the_range(tmp_path, monkeypatch):
    entry = SimpleNamespace(rfilename="model.safetensors", size=3)

    def fake_run(command, **kwargs):
        output = command[command.index("--output") + 1]
        with open(output, "wb") as stream:
            stream.write(b"abc")
        return SimpleNamespace(returncode=0, stdout="200")

    monkeypatch.setattr(download.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError):
        download.download_ranges(tmp_path, entry, "https://example.invalid")
    assert not (tmp_path / entry.rfilename).exists()


def test_score_head_compatibility_copy_is_guarded_and_never_overwrites(tmp_path, monkeypatch):
    modules = b"known upstream modules"
    head = b'{"true_token_id": 1, "false_token_id": 0}'
    (tmp_path / "modules.json").write_bytes(modules)
    (tmp_path / "1_LogitScore").mkdir()
    (tmp_path / "1_LogitScore" / "config.json").write_bytes(head)
    monkeypatch.setattr(compat, "MODULES_GIT_SHA", compat._git_blob_sha(modules))
    monkeypatch.setattr(compat, "HEAD_CONFIG_GIT_SHA", compat._git_blob_sha(head))
    compat.ensure_pinned_score_head(tmp_path)
    target = tmp_path / "1_CausalScoreHead" / "config.json"
    assert target.read_bytes() == head
    compat.ensure_pinned_score_head(tmp_path)
    target.write_bytes(b"user data")
    with pytest.raises(ValueError, match="拒绝覆盖"):
        compat.ensure_pinned_score_head(tmp_path)
    assert target.read_bytes() == b"user data"
