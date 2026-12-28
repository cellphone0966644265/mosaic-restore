"""Video -> training dataset extraction tests."""
from __future__ import annotations

from pathlib import Path
import subprocess
import threading

import pytest

from adapters import default_adapter, get_adapter
from core.dataset import (
    DatasetFormatError,
    SphericalChunkDataset,
    initial_lead_frames,
    load_and_validate_dataset,
)
from core.video_dataset import extract_video_frame_range, extract_video_to_dataset


def _make_video(path: Path, *, size: str = "64x32", rate: int = 8, duration: float = 1.0, fmt: str | None = "180-sbs-eqr") -> Path:
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostdin",
        "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}:duration={duration}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
    ]
    if fmt is not None:
        cmd += ["-metadata", f"format={fmt}"]
    cmd += ["-movflags", "use_metadata_tags", str(path)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return path


def test_video_extracts_valid_dataset_and_reuses(tmp_path):
    video = _make_video(tmp_path / "clean.mp4")
    out = tmp_path / "frames"
    events = []
    res = extract_video_to_dataset(
        video, out, default_adapter(), extract_fps=4.0, max_frames=4,
        progress_cb=events.append,
    )
    assert res["reused"] is False
    assert res["frames"] == 4
    assert (res["width"], res["height"]) == (64, 32)
    assert res["fps"] == 4.0
    meta = load_and_validate_dataset(out, default_adapter())
    assert len(meta.samples) == 1 and len(meta.samples[0]["frames"]) == 4
    raw = meta.raw
    assert raw["format"] == "180-sbs-eqr"
    assert raw["source"]["video"] == str(video.resolve())
    assert raw["source"]["max_frames"] == 4
    for rel in meta.samples[0]["frames"]:
        assert (out / rel).is_file()
    assert any(p.get("done_extract") for p in events)
    assert any(p.get("stage") == "extract" and p.get("done") == 4 for p in events)

    # Same source + options reuses the extracted frame cache.
    reused = extract_video_to_dataset(video, out, default_adapter(), extract_fps=4.0, max_frames=4)
    assert reused["reused"] is True and reused["frames"] == 4

    # Changing extraction options forces re-extraction.
    changed = extract_video_to_dataset(video, out, default_adapter(), extract_fps=8.0, max_frames=3)
    assert changed["reused"] is False and changed["frames"] == 3
    assert changed["fps"] == 8.0


def test_video_default_keeps_source_fps_and_all_frames(tmp_path):
    video = _make_video(tmp_path / "clean8.mp4", rate=8, duration=1.0)
    out = tmp_path / "all_frames"
    res = extract_video_to_dataset(video, out, default_adapter())
    assert res["reused"] is False
    assert res["frames"] == 8
    assert res["fps"] == pytest.approx(8.0)
    assert res["source"]["extract_fps"] == pytest.approx(8.0)
    # Default source mode is cached and reusable.
    reused = extract_video_to_dataset(video, out, default_adapter())
    assert reused["reused"] is True and reused["frames"] == 8
    # An explicit lower FPS still samples fewer frames when time/disk is tight.
    sampled = extract_video_to_dataset(video, out, default_adapter(), extract_fps=4.0)
    assert sampled["reused"] is False and sampled["frames"] == 4


def test_extract_video_frame_range_writes_selected_frames(tmp_path):
    video = _make_video(tmp_path / "clean.mp4", rate=8, duration=1.0)
    out = tmp_path / "range_frames"
    rels = extract_video_frame_range(video, out, default_adapter(), 2, 5)
    assert len(rels) == 3
    assert rels[0].endswith("frame_000002.png")
    assert rels[1].endswith("frame_000003.png")
    assert rels[2].endswith("frame_000004.png")
    for rel in rels:
        assert (out / rel).is_file()


def test_initial_lead_frames_covers_first_three_chunks():
    # chunk_size=4 -> chunk starts 0,2,4,...; first 3 chunks end at frame 8
    assert initial_lead_frames(20, 4) == 8
    assert initial_lead_frames(8, 4) == 8
    assert initial_lead_frames(3, 4) == 3


def test_extract_video_to_dataset_lazy_extracts_lead_in_only(tmp_path):
    video = _make_video(tmp_path / "clean.mp4", rate=5, duration=4.0)  # 20 frames
    out = tmp_path / "frames"
    res = extract_video_to_dataset(video, out, default_adapter(), chunk_size=4)
    assert res["total_frames"] == 20
    assert res["lead_frames"] == 8
    assert res["frames"] == 8
    # dataset.json lists all frames, but only the lead-in frames exist on disk
    import json

    raw = json.loads((out / "dataset.json").read_text())
    sample_frames = raw["samples"][0]["frames"]
    assert len(sample_frames) == 20
    for i in range(8):
        assert (out / sample_frames[i]).is_file()
    for i in range(8, 20):
        assert not (out / sample_frames[i]).is_file()


def test_lazy_dataset_materializes_missing_chunk_frames(tmp_path):
    video = _make_video(tmp_path / "clean.mp4", rate=5, duration=4.0)  # 20 frames
    out = tmp_path / "frames"
    extract_video_to_dataset(video, out, default_adapter(), chunk_size=4)
    adapter = default_adapter()
    # Loading the dataset must tolerate the missing lead-in tail frames.
    ds = SphericalChunkDataset(out, adapter)
    # chunk index 3 starts at frame 6 and needs frames 6..9.
    item = ds.sample(3)
    assert item["frames"].shape[0] == 4
    # RAM mode: frames are decoded on demand into RAM, not written as PNGs.
    for i in range(len(ds)):
        it = ds.sample(i)
        assert it["frames"].shape[0] == 4
    # No PNG frame files should be required in RAM mode.
    pngs = list((out / "frames").glob("*.png"))
    assert len(pngs) <= 8  # at most lead-in frames, usually 0
    # dataset metadata still lists all frames.
    import json
    raw = json.loads((out / "dataset.json").read_text())
    assert len(raw["samples"][0]["frames"]) == 20


def test_video_rejects_declared_wrong_format(tmp_path):
    video = _make_video(tmp_path / "wrong.mp4", fmt="360-mono-eqr")
    with pytest.raises(DatasetFormatError, match="does not match adapter"):
        extract_video_to_dataset(video, tmp_path / "frames", default_adapter())


def test_video_refuses_to_overwrite_non_dataset_dir(tmp_path):
    video = _make_video(tmp_path / "clean.mp4")
    out = tmp_path / "user_data"
    out.mkdir()
    (out / "important.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(DatasetFormatError, match="refusing to overwrite"):
        extract_video_to_dataset(video, out, default_adapter(), max_frames=2)
    assert (out / "important.txt").read_text(encoding="utf-8") == "keep"


def test_video_extraction_cancellation_cleans_staging(tmp_path):
    video = _make_video(tmp_path / "clean.mp4", duration=2.0)
    out = tmp_path / "frames"
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError, match="cancelled"):
        extract_video_to_dataset(
            video, out, default_adapter(), extract_fps=8.0,
            progress_cb=None, cancel_event=cancel,
        )
    assert not out.exists()
    assert not list(tmp_path.glob(".frames.extracting.*"))


def test_video_requires_positive_fps_and_max_frames(tmp_path):
    video = _make_video(tmp_path / "clean.mp4")
    with pytest.raises(DatasetFormatError, match="extract fps"):
        extract_video_to_dataset(video, tmp_path / "a", default_adapter(), extract_fps=0)
    with pytest.raises(DatasetFormatError, match="max_frames"):
        extract_video_to_dataset(video, tmp_path / "b", default_adapter(), max_frames=0)
