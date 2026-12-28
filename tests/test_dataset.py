"""Dataset format validation and rejection tests."""
from __future__ import annotations

import json

import numpy as np
import pytest

from adapters import default_adapter, get_adapter
from core.dataset import DatasetFormatError, SphericalChunkDataset, load_and_validate_dataset
from conftest import write_tiny_dataset


def test_valid_dataset_loads(adapter, tmp_path):
    root = write_tiny_dataset(tmp_path / "ds", adapter, height=64, frames=4, samples=2)
    meta = load_and_validate_dataset(root, adapter)
    assert meta.width == 128 and meta.height == 64
    assert len(meta.samples) == 2
    ds = SphericalChunkDataset(root, adapter, chunk_size=4)
    assert len(ds) >= 2
    item = ds[0]
    assert item["frames"].shape == (4, 64, 128, 3)
    assert float(item["frames"].min()) >= 0.0 and float(item["frames"].max()) <= 1.0


def test_reject_wrong_format(adapter, tmp_path):
    root = write_tiny_dataset(tmp_path / "ds_wrong_format", adapter, fmt="360-mono-eqr")
    with pytest.raises(DatasetFormatError, match="format mismatch"):
        load_and_validate_dataset(root, adapter)
    with pytest.raises(DatasetFormatError):
        SphericalChunkDataset(root, adapter, chunk_size=4)


@pytest.mark.parametrize(
    "field,value,needle",
    [
        ("stereo", "tb", "stereo mismatch"),
        ("projection", "fisheye", "projection mismatch"),
        ("fov_lon_deg", 360.0, "fov_lon_deg mismatch"),
        ("fov_lat_deg", 120.0, "fov_lat_deg mismatch"),
    ],
)
def test_reject_wrong_projection_or_stereo(adapter, tmp_path, field, value, needle):
    root = write_tiny_dataset(tmp_path / f"ds_{field}", adapter)
    meta_path = root / "dataset.json"
    meta = json.loads(meta_path.read_text())
    meta[field] = value
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(DatasetFormatError, match=needle):
        load_and_validate_dataset(root, adapter)


def test_reject_missing_metadata_and_frame(adapter, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DatasetFormatError, match="dataset metadata not found"):
        load_and_validate_dataset(empty, adapter)

    root = write_tiny_dataset(tmp_path / "ds_missing_frame", adapter)
    meta_path = root / "dataset.json"
    meta = json.loads(meta_path.read_text())
    meta["samples"][0]["frames"][0] = "s0/nope.png"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(DatasetFormatError, match="missing frame"):
        load_and_validate_dataset(root, adapter)


def test_reject_sample_level_mismatch_and_bad_size(adapter, tmp_path):
    root = write_tiny_dataset(tmp_path / "ds_sample", adapter)
    meta_path = root / "dataset.json"
    meta = json.loads(meta_path.read_text())
    meta["samples"][1]["meta"] = {"format": "360-mono-eqr", "stereo": "mono"}
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(DatasetFormatError, match="sample #1 metadata mismatch"):
        load_and_validate_dataset(root, adapter)

    root2 = write_tiny_dataset(tmp_path / "ds_bad_size", adapter)
    meta_path = root2 / "dataset.json"
    meta = json.loads(meta_path.read_text())
    meta["width"] = 256  # JSON says 256 but frames are 128 wide
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(DatasetFormatError, match="expected 256x64"):
        load_and_validate_dataset(root2, adapter)


def test_reject_mono_adapter_on_sbs_dataset(adapter, tmp_path):
    root = write_tiny_dataset(tmp_path / "ds_mono", adapter)
    a360 = get_adapter("360-mono-eqr")
    with pytest.raises(DatasetFormatError):
        load_and_validate_dataset(root, a360)


def test_dataset_lazy_chunk_loading_and_train_downscale(tmp_path, monkeypatch):
    """Large video samples must not be fully cached in host RAM; each request
    loads only T frames, downscaled to max_width (divisible by 4)."""
    from adapters import default_adapter
    import core.dataset as dataset_mod

    adapter = default_adapter()
    root = write_tiny_dataset(tmp_path / "ds_big", adapter, height=64, frames=6, samples=1)
    ds = dataset_mod.SphericalChunkDataset(root, adapter, chunk_size=2, max_width=32)
    assert not hasattr(ds, "_cache")
    assert (ds.train_width, ds.train_height) == (32, 16)

    calls = []
    orig = dataset_mod.load_sbs_frames

    def spy(r, rel_paths, **kwargs):
        calls.append((list(rel_paths), kwargs.get("max_width")))
        return orig(r, rel_paths, **kwargs)

    monkeypatch.setattr(dataset_mod, "load_sbs_frames", spy)
    item = ds.sample(1)
    assert item["frames"].shape == (2, 16, 32, 3)
    assert item["frames"].dtype.name == "float32"
    assert len(calls) == 1 and len(calls[0][0]) == 2 and calls[0][1] == 32

    # Validation of source dataset still records original dimensions.
    assert (ds.meta.width, ds.meta.height) == (128, 64)

    from core.trainer import DEFAULT_TRAIN_CONFIG

    assert DEFAULT_TRAIN_CONFIG["data"]["max_width"] == 768
