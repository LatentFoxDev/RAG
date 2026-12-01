import hashlib
import json

import pytest

from scripts.quantize_qwen_vl_nf4 import source_weights
from scripts.verify_qwen_vl_nf4 import verify


def test_source_index_rejects_paths_outside_checkpoint(tmp_path):
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": {"layer.weight": "../outside.safetensors"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="无效路径"):
        source_weights(tmp_path)
    path.write_text(json.dumps({"weight_map": {"layer.weight": "model-1.safetensors"}}), encoding="utf-8")
    assert source_weights(tmp_path) == {"layer.weight": "model-1.safetensors"}


def test_unsharded_checkpoint_needs_no_index(tmp_path):
    assert source_weights(tmp_path) == {}


def test_quantized_verification_requires_matching_bytes_before_refresh(tmp_path, monkeypatch):
    name = "model-00001.safetensors"
    weight = tmp_path / name
    weight.write_bytes(b"good")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer.weight": name}}), encoding="utf-8"
    )
    marker = tmp_path / ".research-agent-quantized.json"
    marker.write_text(
        json.dumps(
            {
                "quantization": "bitsandbytes-nf4-double",
                "weights": {name: {"size": 4, "sha256": hashlib.sha256(b"good").hexdigest(), "mtime_ns": 0}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("scripts.verify_qwen_vl_nf4._validate_checkpoint", lambda _: None)
    with pytest.raises(ValueError, match="时间戳"):
        verify(tmp_path)
    assert verify(tmp_path, refresh_timestamps=True) == 1
    saved = marker.read_text(encoding="utf-8")
    weight.write_bytes(b"evil")
    with pytest.raises(ValueError, match="哈希不符"):
        verify(tmp_path, refresh_timestamps=True)
    assert marker.read_text(encoding="utf-8") == saved
