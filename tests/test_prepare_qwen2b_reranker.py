import hashlib
import json

import pytest

from scripts.prepare_qwen2b_reranker import (
    REPO,
    REVISION,
    git_blob_hash,
    prepare_directory,
    verify_small_file,
)


def test_download_directory_never_adopts_or_overwrites_unrelated_files(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    sentinel = existing / "important"
    sentinel.write_bytes(b"keep")
    with pytest.raises(ValueError, match="拒绝覆盖"):
        prepare_directory(existing)
    assert sentinel.read_bytes() == b"keep"

    managed = tmp_path / "new-model"
    prepare_directory(managed)
    prepare_directory(managed)
    marker = managed / ".research-agent-download.json"
    assert json.loads(marker.read_text(encoding="utf-8")) == {"repo": REPO, "revision": REVISION}
    marker.write_text(json.dumps({"repo": "other", "revision": REVISION}), encoding="utf-8")
    with pytest.raises(ValueError, match="其他模型版本"):
        prepare_directory(managed)


def test_small_model_files_are_verified_against_official_blob_or_lfs(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b"test contents")
    size = path.stat().st_size
    verify_small_file(path, {"size": size, "blobId": git_blob_hash(b"test contents")})
    verify_small_file(path, {"size": size, "lfs": {"sha256": hashlib.sha256(b"test contents").hexdigest()}})
    with pytest.raises(ValueError, match="哈希不符"):
        verify_small_file(path, {"size": size, "blobId": "wrong"})
    assert path.read_bytes() == b"test contents"
