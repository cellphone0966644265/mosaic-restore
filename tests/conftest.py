from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters import default_adapter, get_adapter  # noqa: E402

import torch  # noqa: E402


@pytest.fixture(scope="session")
def adapter():
    return default_adapter()


@pytest.fixture(scope="session")
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_clean_frames(height: int, width_eye: int, frames: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = height, width_eye * 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((frames, h, w, 3), dtype=np.float32)
    for t in range(frames):
        r = 0.5 + 0.4 * np.sin(xx / 9.0 + t * 0.3)
        g = 0.5 + 0.4 * np.cos(yy / 7.0 - t * 0.2)
        b = 0.5 + 0.3 * np.sin((xx + yy) / 11.0 + t * 0.1)
        fine = 0.08 * np.sin(xx * 1.7 + yy * 1.3)
        out[t] = np.clip(np.stack([r + fine, g - fine, b], axis=-1) + rng.normal(0, 0.01, (h, w, 1)), 0, 1)
    return out


def write_tiny_dataset(root: Path, adapter, *, height: int = 64, frames: int = 4, samples: int = 2, fmt: str | None = None, fps: float = 8.0) -> Path:
    """Write a valid tiny 180 SBS dataset with clean frames (PNG)."""
    from PIL import Image
    import json

    root.mkdir(parents=True, exist_ok=True)
    width_eye = height
    width = width_eye * 2
    sample_list = []
    for si in range(samples):
        frames_arr = make_clean_frames(height, width_eye, frames, seed=20 + si)
        rels = []
        for fi, fr in enumerate(frames_arr):
            rel = f"s{si}/f{fi:02d}.png"
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((fr * 255).round().astype(np.uint8)).save(p)
            rels.append(rel)
        sample_list.append({"id": f"s{si}", "frames": rels})
    meta = {
        "format": fmt if fmt is not None else adapter.name,
        "stereo": adapter.spec.stereo,
        "projection": adapter.spec.projection,
        "fov_lon_deg": adapter.spec.lon_fov_deg,
        "fov_lat_deg": adapter.spec.lat_fov_deg,
        "width": width,
        "height": height,
        "fps": fps,
        "samples": sample_list,
    }
    (root / "dataset.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return root


def tiny_train_config(tmp_path: Path, dataset_root: Path, checkpoint_dir: Path, **train_overrides) -> dict:
    from core.trainer import load_train_config

    cfg = load_train_config(
        None,
        {
            "adapter": "180-sbs-eqr",
            "seed": 123,
            "data.root": str(dataset_root),
            "data.chunk_size": 4,
            "data.batch_size": 1,
            "data.val_chunks": 1,
            "model.mode": "fast_restorer",
            "model.base_channels": 8,
            "model.patch_channels": 8,
            "model.max_freq": 16,
            "generator.zero_prob": 0.0,
            "generator.max_regions": 2,
            "train.epochs": 1,
            "train.steps_per_epoch": 1,
            "train.lr": 2e-4,
            "train.precision": "fp32",
            "train.device": "auto",
            "train.checkpoint_dir": str(checkpoint_dir),
            "train.checkpoint_every": 1,
            "train.val_every": 1,
            "train.log_file": str(tmp_path / "train.log"),
            **{f"train.{k}": v for k, v in train_overrides.items()},
        },
    )
    return cfg
