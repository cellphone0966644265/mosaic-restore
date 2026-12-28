"""Smoke data, CLI, video probe and streaming inference tests."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from adapters import default_adapter, get_adapter
from core.pipeline import VideoFormatError, probe_video, run_inference
from core.trainer import Trainer
from conftest import tiny_train_config

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "mosaic_cli.py"


@pytest.fixture(scope="session")
def smoke_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke")
    cmd = [
        sys.executable, str(ROOT / "scripts" / "generate_smoke_data.py"),
        "--out", str(out), "--height", "48", "--samples", "1", "--frames", "4", "--fps", "4",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-1000:]
    info = json.loads(res.stdout)
    return {"root": out, "dataset": Path(info["dataset"]), "video": Path(info["video"]), "synthetic": out / "synthetic_masks.json"}


def test_smoke_dataset_and_video_metadata(smoke_data):
    adapter = default_adapter()
    checks = json.loads(smoke_data["synthetic"].read_text())["checks"]
    assert checks["multi_region_chunk_found"] and checks["has_near_and_far"] and checks["random_multi_region"]
    info = probe_video(smoke_data["video"], adapter, strict_format=True)
    assert (info["width"], info["height"]) == (96, 48)
    assert info["audio"] is not None
    assert info["tags"].get("title") == "Mosaic Restore Smoke Test"
    assert info["tags"].get("format") == "180-sbs-eqr"
    assert info["declared_format_matches"] is True
    assert info["color_space"] == "bt709"
    # dataset validation works on generated smoke dataset
    from core.dataset import load_and_validate_dataset

    meta = load_and_validate_dataset(smoke_data["dataset"], adapter)
    assert meta.width == 96 and meta.height == 48


def test_probe_rejects_declared_wrong_format(tmp_path):
    bad = tmp_path / "wrong_fmt.mp4"
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=96x48:d=1:r=4",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-metadata", "format=360-mono-eqr", "-metadata", "stereo=mono",
        "-movflags", "use_metadata_tags", str(bad),
    ]
    subprocess.run(cmd, check=True)
    adapter = default_adapter()
    with pytest.raises(VideoFormatError, match="does not match adapter"):
        probe_video(bad, adapter)
    # The same clip probed with the 360 mono adapter is accepted format-wise (SBS false, but resolution arbitrary allowed)
    a360 = get_adapter("360-mono-eqr")
    info = probe_video(bad, a360)
    assert info["declared_format_matches"] is True


def test_cli_verify_env(capsys):
    import mosaic_cli

    rc = mosaic_cli.main(["verify-env", "--json"])
    out = capsys.readouterr().out
    data = json.loads(out)
    assert rc == 0, data.get("issues")
    assert data["ok"] is True
    assert data["versions"]["cuda_available"] is True
    assert "180-sbs-eqr" in data["adapters"]
    assert "gfx1103" in str(data["versions"].get("device_arch", "")) or "gfx110" in str(data["versions"].get("device_arch", ""))


def test_cli_probe(capsys, smoke_data):
    import mosaic_cli

    rc = mosaic_cli.main(["probe", str(smoke_data["video"]), "--format", "180-sbs-eqr", "--strict-format", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["width"] == 96 and out["declared_format_matches"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="end-to-end inference test runs on ROCm GPU")
def test_cli_train_dryrun_and_render(tmp_path, smoke_data, capsys):
    import mosaic_cli

    # 1) quick training to produce a unified checkpoint
    cfg = tiny_train_config(
        tmp_path, smoke_data["dataset"], tmp_path / "ckpt",
        epochs=1, steps_per_epoch=1, precision="bf16",
    )
    trainer = Trainer(cfg)
    result = trainer.fit()
    ckpt = Path(result.last_checkpoint)
    assert ckpt.is_file()
    capsys.readouterr()

    # 2) CLI dry-run (no output needed)
    rc = mosaic_cli.main([
        "infer", str(smoke_data["video"]), "--dry-run",
        "--format", "180-sbs-eqr", "--checkpoint", str(ckpt),
        "--chunk-size", "4", "--tile-size", "24",
    ])
    plan = json.loads(capsys.readouterr().out)
    assert rc == 0 and plan["dry_run"] is True
    assert plan["adapter"]["name"] == "180-sbs-eqr"
    assert plan["target"]["width"] == 96 and plan["target"]["height"] == 48
    assert plan["estimated_chunks"] == 6
    assert plan["audio"] is not None

    # 3) real render through CLI with preview saving
    out_video = tmp_path / "out.mp4"
    preview_prefix = tmp_path / "preview" / "last"
    rc = mosaic_cli.main([
        "infer", str(smoke_data["video"]), str(out_video),
        "--format", "180-sbs-eqr", "--checkpoint", str(ckpt),
        "--chunk-size", "4", "--tile-size", "24", "--mask-threshold", "0.1",
        "--precision", "auto", "--save-preview", str(preview_prefix),
    ])
    res = json.loads(capsys.readouterr().out)
    assert rc == 0, res
    assert out_video.is_file() and out_video.stat().st_size > 1000
    assert res["frames_written"] == 24
    assert res["chunks"] == 6
    from core.pipeline import _resolve_precision
    expected_precision, _ = _resolve_precision("auto", res["device"])
    assert res["precision"] == expected_precision
    # preview panels (Mask | Spherical Patch | Restored | Seam Diff) saved
    for suffix in ("_panels.png", "_patch.png", "_mask.png", "_seam_diff.png"):
        assert (preview_prefix.parent / (preview_prefix.name + suffix)).is_file()
    from PIL import Image

    with Image.open(preview_prefix.parent / (preview_prefix.name + "_panels.png")) as im:
        assert im.size == (1024, 256)

    # 4) output integrity: audio + metadata + colour preserved, frame count/resolution kept
    adapter = default_adapter()
    info = probe_video(out_video, adapter, strict_format=True)
    assert (info["width"], info["height"]) == (96, 48)
    assert info["audio"] is not None and info["audio"]["codec"] == "aac"
    assert info["tags"].get("title") == "Mosaic Restore Smoke Test"
    assert info["tags"].get("artist") == "Local Synthetic"
    assert info["tags"].get("format") == "180-sbs-eqr"
    assert info["color_space"] == "bt709"
    assert info["total_frames"] == 24

    # 5) no-mask path (threshold=0.999) handles clean chunks without errors
    out_clean = tmp_path / "out_clean.mp4"
    plan2 = run_inference(
        smoke_data["video"], out_clean,
        {"format": "180-sbs-eqr", "checkpoint": str(ckpt), "chunk_size": 2, "tile_size": 24,
         "mask_threshold": 0.999, "precision": "fp32", "save_preview": None},
    )
    assert out_clean.is_file() and plan2["frames_written"] == 24
    info2 = probe_video(out_clean, adapter)
    assert info2["audio"] is not None and info2["total_frames"] == 24


@pytest.mark.skipif(not torch.cuda.is_available(), reason="OOM fallback test runs a tiny GPU inference")
def test_inference_oom_auto_reduces_chunk(tmp_path, smoke_data, monkeypatch):
    import core.pipeline as pipeline_mod

    cfg = tiny_train_config(
        tmp_path, smoke_data["dataset"], tmp_path / "ckpt",
        epochs=1, steps_per_epoch=1, precision="fp32",
    )
    trainer = Trainer(cfg)
    ckpt = Path(trainer.fit().last_checkpoint)

    orig = pipeline_mod._process_chunk_eyes
    state = {"failed": False}

    def flaky(frames, *args, **kwargs):
        if frames.shape[0] >= 4 and not state["failed"]:
            state["failed"] = True
            raise RuntimeError("HIP out of memory (simulated)")
        return orig(frames, *args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "_process_chunk_eyes", flaky)
    out_video = tmp_path / "oom_out.mp4"
    res = pipeline_mod.run_inference(
        smoke_data["video"], out_video,
        {"format": "180-sbs-eqr", "checkpoint": str(ckpt), "chunk_size": 4, "tile_size": 24,
         "mask_threshold": 0.1, "precision": "fp32", "save_preview": None},
    )
    assert state["failed"] is True
    assert any("chunk 4->2+2" in r for r in res["oom_reductions"])
    assert res["frames_written"] == 24
    assert out_video.is_file()


def test_cli_prepare_dataset_from_video(tmp_path, smoke_data, capsys):
    import mosaic_cli

    out_dir = tmp_path / "video_frames"
    rc = mosaic_cli.main([
        "prepare-dataset", str(smoke_data["video"]),
        "--output", str(out_dir), "--format", "180-sbs-eqr",
        "--fps", "4", "--max-frames", "4", "--json",
    ])
    res = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert res["frames"] == 4 and res["reused"] is False
    assert res["width"] == 96 and res["height"] == 48
    from core.dataset import load_and_validate_dataset

    meta = load_and_validate_dataset(out_dir, default_adapter())
    assert meta.fps == 4.0 and len(meta.samples[0]["frames"]) == 4

    rc = mosaic_cli.main([
        "prepare-dataset", str(smoke_data["video"]),
        "--output", str(out_dir), "--format", "180-sbs-eqr",
        "--fps", "4", "--max-frames", "4", "--json",
    ])
    res2 = json.loads(capsys.readouterr().out)
    assert rc == 0 and res2["reused"] is True and res2["frames"] == 4


def test_cli_train_accepts_video_and_extracts_frames(tmp_path, smoke_data, capsys):
    import mosaic_cli

    cfg = tiny_train_config(
        tmp_path, tmp_path / "unused_dataset", tmp_path / "ckpt",
        epochs=1, steps_per_epoch=1, precision="fp32",
    )
    cfg_path = tmp_path / "video_train.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    frames_dir = tmp_path / "auto_frames"
    rc = mosaic_cli.main([
        "train", "--config", str(cfg_path),
        "--video", str(smoke_data["video"]),
        "--dataset-dir", str(frames_dir),
        "--extract-fps", "4", "--max-frames", "4",
        "--max-steps", "1",
    ])
    res = json.loads(capsys.readouterr().out)
    assert rc == 0, res
    assert res["global_step"] == 1
    assert res["dataset_root"] == str(frames_dir)
    # RAM mode: no PNG frames written to disk.
    assert res["video_extraction"]["ram_only"] is True
    assert res["video_extraction"]["total_frames"] >= 4
    assert (frames_dir / "dataset.json").is_file()
    assert not any((frames_dir / "frames").glob("*.png"))
    assert Path(res["last_checkpoint"]).is_file()


def test_cli_help_and_bad_args(capsys):
    import mosaic_cli

    for cmd in ("verify-env", "probe", "bench", "prepare-dataset", "train", "infer"):
        with pytest.raises(SystemExit) as exc:
            mosaic_cli.build_parser().parse_args([cmd, "--help"])
        assert exc.value.code == 0
    capsys.readouterr()
    prep = mosaic_cli.build_parser().parse_args(["prepare-dataset", "in.mp4"])
    assert prep.fps is None
    tr = mosaic_cli.build_parser().parse_args(["train", "--video", "in.mp4", "--min-regions", "10", "--max-regions", "20"])
    assert tr.min_regions == 10 and tr.max_regions == 20
    assert tr.extract_fps is None
    inf = mosaic_cli.build_parser().parse_args(["infer", "in.mp4", "--max-regions", "20"])
    assert inf.max_regions == 20
    # infer without output and without --dry-run returns error code 2
    rc = mosaic_cli.main(["infer", "does_not_exist.mp4"])
    assert rc == 2
