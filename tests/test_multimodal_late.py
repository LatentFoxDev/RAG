import hashlib
import json
import zlib

import numpy as np
import pytest

from research_agent import colsmol_encoder
from research_agent.multimodal_late import _pack, _unpack
from research_agent.visual_encoder import VisualModelError


def test_multivector_storage_bounds_and_rejects_corruption():
    data = np.arange(384, dtype=np.float32).reshape(3, 128) / 1000
    count, dimension, packed = _pack(data)
    assert count == 3 and dimension == 128
    assert np.allclose(_unpack(count, dimension, packed), data, atol=0.0005)
    with pytest.raises(VisualModelError):
        _unpack(1, 128, zlib.compress(b"x" * 1_000_000))
    with pytest.raises(VisualModelError):
        _unpack(4097, 128, packed)
    with pytest.raises(VisualModelError):
        _pack(np.full((1, 128), np.nan))
    with pytest.raises(VisualModelError):
        _pack(np.full((1, 128), 100_000.0))


def test_local_multivector_weights_and_config_are_pinned(tmp_path, monkeypatch):
    root = tmp_path
    base = root / "models" / "base"
    adapter = root / "models" / "adapter"
    base.mkdir(parents=True)
    for name in colsmol_encoder.ADAPTER_FILES:
        path = adapter / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"base-weight")
    config = {"base_model_name_or_path": "models/base", "r": 32}
    (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(colsmol_encoder, "ROOT", root)
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        colsmol_encoder, "PINNED_CONFIG_HASHES", {"adapter/modules.json": sha(adapter / "modules.json")}
    )
    monkeypatch.setattr(colsmol_encoder, "ADAPTER_WEIGHT_SHA", sha(adapter / "adapter_model.safetensors"))
    monkeypatch.setattr(colsmol_encoder, "PROJECTION_SHA", sha(adapter / "1_Dense/model.safetensors"))
    monkeypatch.setattr(colsmol_encoder, "BASE_WEIGHT_SHA", sha(base / "model.safetensors"))
    canonical = hashlib.sha256(
        json.dumps({"r": 32}, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setattr(colsmol_encoder, "CANONICAL_ADAPTER_CONFIG_SHA", canonical)
    assert colsmol_encoder._identity(adapter, base).startswith("vidore/colSmol-500M")
    (adapter / "modules.json").write_text("{}", encoding="utf-8")
    with pytest.raises(VisualModelError, match="配置"):
        colsmol_encoder._identity(adapter, base)
