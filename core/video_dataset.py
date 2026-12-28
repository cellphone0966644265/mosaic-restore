"""Automatic video -> clean spherical training dataset extraction.

The Train workflow accepts a clean (uncensored) Equirectangular SBS/360 video
as its primary input.  This module probes the clip, validates its declared
projection/stereo metadata against the selected spherical adapter, streams
decoded frames through ffmpeg at the requested sampling rate, writes PNG
frames plus a ``dataset.json`` compatible with :mod:`core.dataset`, and
validates the result before atomically replacing the output directory.

No flat 2-D geometry is invented here: every frame keeps the native
spherical projection declared by the adapter/video metadata.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np
from PIL import Image

from .dataset import DatasetFormatError, load_and_validate_dataset
from .pipeline import VideoFormatError, probe_video

ProgressCallback = Callable[[dict[str, Any]], None]

_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".avi", ".ts", ".mts", ".m2ts"}


def _declared_adapter_metadata(tags: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    """Extract only the format metadata explicitly declared by the video."""
    meta: dict[str, Any] = {}
    for key in ("format", "stereo", "projection"):
        if key in tags:
            meta[key] = tags[key]
    fov_map = {
        "fov_lon_deg": "fov_lon_deg",
        "fov_lon": "fov_lon_deg",
        "lon_fov_deg": "fov_lon_deg",
        "fov_lat_deg": "fov_lat_deg",
        "fov_lat": "fov_lat_deg",
        "lat_fov_deg": "fov_lat_deg",
    }
    for tag_key, meta_key in fov_map.items():
        if tag_key in tags:
            try:
                meta[meta_key] = float(tags[tag_key])
            except (TypeError, ValueError):
                pass
    if meta:
        meta["width"] = width
        meta["height"] = height
    return meta


def _validate_video_for_adapter(video: Path, adapter: Any) -> dict[str, Any]:
    try:
        info = probe_video(video, adapter, strict_format=False)
    except VideoFormatError as exc:
        raise DatasetFormatError(str(exc)) from exc
    width, height = int(info["width"]), int(info["height"])
    if width <= 0 or height <= 0:
        raise DatasetFormatError(f"video has invalid dimensions: {width}x{height}")
    try:
        adapter.validate_frame_shape((height, width, 3))
    except Exception as exc:
        raise DatasetFormatError(f"video {video.name} does not match adapter {adapter.name}: {exc}") from exc
    declared = _declared_adapter_metadata(info.get("tags") or {}, width, height)
    if declared:
        errors = adapter.validate_metadata(declared)
        if errors:
            raise DatasetFormatError(
                f"video {video.name} metadata does not match adapter {adapter.name}: {'; '.join(errors)}"
            )
    info["adapter_meta"] = declared
    return info


def _source_fingerprint(
    video: Path,
    adapter_name: str,
    extract_fps: float,
    max_frames: int | None,
) -> dict[str, Any]:
    st = video.stat()
    return {
        "video": str(video.resolve()),
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "adapter": adapter_name,
        "extract_fps": round(float(extract_fps), 6),
        "max_frames": None if max_frames is None else int(max_frames),
    }


def _dataset_is_reusable(
    root: Path,
    fingerprint: dict[str, Any],
    adapter: Any,
) -> dict[str, Any] | None:
    meta_path = root / "dataset.json"
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        src = raw.get("source")
        if not isinstance(src, dict):
            return None
        for key, value in fingerprint.items():
            # Backward compat: older complete caches have no lazy fields.
            # A complete cache (no chunk_size in src) is reusable regardless
            # of lazy params in the new request.
            if key in ("chunk_size", "lookahead_chunks") and "chunk_size" not in src:
                continue
            if src.get(key) != value:
                return None
        meta = load_and_validate_dataset(
            root,
            adapter,
            allow_missing=("chunk_size" in src) if isinstance(src, dict) else False,
        )
    except Exception:
        return None
    frames = sum(len(s["frames"]) for s in meta.samples)
    return {
        "output": str(root),
        "video": fingerprint["video"],
        "reused": True,
        "frames": frames,
        "width": meta.width,
        "height": meta.height,
        "fps": meta.fps,
        "format": adapter.name,
        "duration": src.get("duration"),
        "source_fps": src.get("source_fps"),
        "samples": len(meta.samples),
        "dataset_json": str(meta_path),
        "source": src,
    }


def _ensure_replaceable(root: Path) -> None:
    if not root.exists():
        return
    if not root.is_dir():
        raise DatasetFormatError(f"dataset output path is not a directory: {root}")
    try:
        entries = list(root.iterdir())
    except OSError as exc:
        raise DatasetFormatError(f"cannot inspect dataset output directory {root}: {exc}") from exc
    if entries and not (root / "dataset.json").is_file():
        raise DatasetFormatError(
            f"refusing to overwrite non-dataset directory: {root} "
            "(it has no dataset.json; choose an empty path or a previous frame cache)"
        )


def decode_video_frame_range(
    video: str | Path,
    adapter: Any,
    start: int,
    end: int,
) -> list[np.ndarray]:
    """Decode frames [start, end) into RAM as RGB uint8 arrays (H,W,3)."""
    if start < 0:
        raise DatasetFormatError("start must be >= 0")
    if end <= start:
        raise DatasetFormatError("end must be > start")
    info = _validate_video_for_adapter(Path(video), adapter)
    width, height = int(info["width"]), int(info["height"])
    frame_bytes = width * height * 3
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(video),
        "-map", "0:v:0", "-an", "-sn", "-dn",
        "-vf", f"select='between(n,{start},{end - 1})'",
        "-vsync", "0",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 2)
    frames: list[np.ndarray] = []
    try:
        for _idx in range(start, end):
            raw = proc.stdout.read(frame_bytes) if proc.stdout is not None else b""
            if not raw:
                break
            if len(raw) != frame_bytes:
                raise RuntimeError(f"truncated frame data for frame {_idx}")
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
            frames.append(arr)
        # drain
        if proc.stdout is not None:
            try:
                while proc.stdout.read(frame_bytes):
                    pass
            except Exception:
                pass
        rc = proc.wait()
        if rc != 0:
            # tolerate early EOF
            pass
        return frames
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def extract_video_frame_range(
    video: str | Path,
    output_root: str | Path,
    adapter: Any,
    start: int,
    end: int,
) -> list[str]:
    """Extract video frames with indices in [start, end).

    Writes ``frames/frame_XXXXXX.png`` under *output_root* and returns the
    relative paths for the extracted frames.  Missing frame indices (the
    video has fewer frames) are simply skipped.
    """
    if start < 0:
        raise DatasetFormatError("start must be >= 0")
    if end <= start:
        raise DatasetFormatError("end must be > start")
    info = _validate_video_for_adapter(Path(video), adapter)
    width, height = int(info["width"]), int(info["height"])
    frame_bytes = width * height * 3
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(video),
        "-map", "0:v:0", "-an", "-sn", "-dn",
        "-vf", f"select='between(n,{start},{end - 1})'",
        "-vsync", "0",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=frame_bytes * 2,
    )
    rels: list[str] = []
    try:
        output_root = Path(output_root)
        (output_root / "frames").mkdir(parents=True, exist_ok=True)
        for idx in range(start, end):
            raw = proc.stdout.read(frame_bytes) if proc.stdout is not None else b""
            if not raw:
                break
            if len(raw) != frame_bytes:
                raise RuntimeError(f"truncated frame data for frame {idx}")
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            rel = f"frames/frame_{idx:06d}.png"
            Image.fromarray(arr, mode="RGB").save(output_root / rel, format="PNG", compress_level=3)
            rels.append(rel)
        stdout_err = proc.stdout.read() if proc.stdout is not None else b""
        rc = proc.wait()
        if rc != 0:
            msg = stdout_err.decode("utf-8", "replace").strip()
            raise RuntimeError(f"ffmpeg frame range extraction failed (exit {rc}): {msg[:500]}")
        return rels
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def extract_video_to_dataset(
    video: str | Path,
    output_root: str | Path,
    adapter: Any,
    *,
    extract_fps: float | None = None,
    max_frames: int | None = None,
    reuse: bool = True,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    chunk_size: int | None = None,
    lookahead_chunks: int = 3,
    write_frames: bool = True,
) -> dict[str, Any]:
    """Extract clean frames from *video* into a validated training dataset.

    Parameters
    ----------
    video:
        Clean (uncensored) SBS Equirectangular / spherical source video.
    output_root:
        Directory where ``dataset.json`` and PNG frames are written.
    adapter:
        Spherical adapter (e.g. ``180-sbs-eqr``) defining projection/stereo.
    extract_fps:
        Sampling rate for frames saved from the video.  ``None`` (default)
        keeps the source video's original FPS, i.e. extracts every decoded
        frame.  Pass a lower value such as ``8`` to reduce time/disk usage.
    max_frames:
        Optional hard cap on the number of extracted frames.
    reuse:
        Reuse an existing dataset directory when the source fingerprint and
        extraction options are unchanged.
    progress_cb:
        Receives ``{"stage": "extract", "done", "total", ...}`` updates.
    cancel_event:
        Optional threading.Event; when set, extraction aborts cleanly.
    chunk_size:
        When set, lazy on-demand extraction mode: only the frames covered
        by the first ``lookahead_chunks`` chunks are extracted up front;
        later chunks are materialized from the source video when loaded.
    lookahead_chunks:
        Number of leading chunks extracted initially (default 3).
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed")
    video = Path(video)
    output_root = Path(output_root)
    if not video.is_file():
        raise FileNotFoundError(f"input video not found: {video}")
    if video.suffix.lower() not in _VIDEO_EXTENSIONS:
        # ffprobe/ffmpeg can still decode other containers; only warn via probe.
        pass
    requested_fps: float | None
    if extract_fps is None:
        requested_fps = None
    else:
        try:
            requested_fps = float(extract_fps)
        except (TypeError, ValueError) as exc:
            raise DatasetFormatError(f"invalid extract fps: {extract_fps!r}") from exc
        if not math.isfinite(requested_fps) or requested_fps <= 0:
            raise DatasetFormatError("extract fps must be a positive number")
    if max_frames is not None:
        max_frames = int(max_frames)
        if max_frames <= 0:
            raise DatasetFormatError("max_frames must be positive when specified")
    if chunk_size is not None:
        chunk_size = int(chunk_size)
        if chunk_size <= 0:
            raise DatasetFormatError("chunk_size must be positive")
    if lookahead_chunks is None or int(lookahead_chunks) <= 0:
        raise DatasetFormatError("lookahead_chunks must be a positive integer")
    lookahead_chunks = int(lookahead_chunks)

    info = _validate_video_for_adapter(video, adapter)
    width, height = int(info["width"]), int(info["height"])
    source_fps = float(info.get("fps") or 0.0)
    duration = float(info.get("duration") or 0.0)
    use_source_fps = requested_fps is None
    if use_source_fps:
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise DatasetFormatError(f"could not determine source fps for video: {video}")
        extract_fps = source_fps
    else:
        extract_fps = float(requested_fps)

    fingerprint = _source_fingerprint(video, adapter.name, extract_fps, max_frames)
    fingerprint["width"] = width
    fingerprint["height"] = height
    if chunk_size is not None:
        fingerprint["chunk_size"] = int(chunk_size)
        fingerprint["lookahead_chunks"] = int(lookahead_chunks)
    if reuse:
        reused = _dataset_is_reusable(output_root, fingerprint, adapter)
        if reused is not None:
            if progress_cb:
                progress_cb({
                    "stage": "extract", "done": reused["frames"], "total": reused["frames"],
                    "pct": 100.0, "fps": 0.0, "eta": 0.0, "reused": True, "line":
                    f"Reusing extracted frames: {reused['frames']} PNGs in {output_root}",
                })
            return reused

    _ensure_replaceable(output_root)
    output_root.parent.mkdir(parents=True, exist_ok=True)

    estimated_total = 0
    if use_source_fps and info.get("total_frames"):
        estimated_total = max(1, int(info["total_frames"]))
    elif duration > 0:
        estimated_total = max(1, int(round(duration * extract_fps)))
    elif info.get("total_frames") and source_fps > 0:
        estimated_total = max(1, int(round(float(info["total_frames"]) * extract_fps / source_fps)))
    if max_frames is not None:
        estimated_total = min(estimated_total, max_frames) if estimated_total > 0 else max_frames

    lazy = chunk_size is not None
    lead = 0
    total_frames = 0
    if lazy:
        if not estimated_total or estimated_total <= 0:
            # Cannot determine total frame count -> fall back to eager
            # extraction (safe; avoids crashing on videos with missing metadata).
            lazy = False
        else:
            from .dataset import initial_lead_frames

            total_frames = int(estimated_total)
            lead = initial_lead_frames(total_frames, int(chunk_size), int(lookahead_chunks))
            if lead <= 0 or lead >= total_frames:
                # Nothing to gain from lazy mode.
                lazy = False
                total_frames = 0
                lead = 0
    # Only mark fingerprint as lazy when we actually use lazy mode.
    if not lazy:
        fingerprint.pop("chunk_size", None)
        fingerprint.pop("lookahead_chunks", None)

    # RAM-only mode: no frame PNGs on disk, only dataset.json metadata.
    # Frames will be decoded on demand into RAM by SphericalChunkDataset.
    if not write_frames:
        if not estimated_total or estimated_total <= 0:
            raise DatasetFormatError("could not determine total frame count for RAM dataset")
        total_frames = int(estimated_total)
        rels = []  # no PNGs written
        stage = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.staging.", dir=str(output_root.parent)))
        try:
            (stage / "frames").mkdir(parents=True, exist_ok=True)
            meta = {
                "name": f"mosaic-restore-video-{video.stem}",
                "description": f"RAM dataset metadata for {video.name}",
                "format": adapter.name,
                "stereo": adapter.spec.stereo,
                "projection": adapter.spec.projection,
                "fov_lon_deg": adapter.spec.lon_fov_deg,
                "fov_lat_deg": adapter.spec.lat_fov_deg,
                "width": width,
                "height": height,
                "fps": extract_fps,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": {
                    **fingerprint,
                    "duration": duration,
                    "source_fps": source_fps,
                    "total_frames": total_frames,
                    "ram_only": True,
                },
                "samples": [
                    {
                        "id": f"video_{video.stem}",
                        "meta": {
                            "format": adapter.name,
                            "stereo": adapter.spec.stereo,
                            "projection": adapter.spec.projection,
                            "fov_lon_deg": adapter.spec.lon_fov_deg,
                            "fov_lat_deg": adapter.spec.lat_fov_deg,
                            "width": width,
                            "height": height,
                        },
                        "frames": [f"frames/frame_{i:06d}.png" for i in range(total_frames)],
                    }
                ],
            }
            (stage / "dataset.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            # allow_missing because no PNGs exist (RAM mode)
            load_and_validate_dataset(stage, adapter, allow_missing=True)
            if output_root.exists():
                shutil.rmtree(output_root)
            os.replace(stage, output_root)
            result = {
                "output": str(output_root),
                "video": str(video.resolve()),
                "reused": False,
                "frames": 0,
                "total_frames": total_frames,
                "lead_frames": 0,
                "width": width,
                "height": height,
                "fps": extract_fps,
                "format": adapter.name,
                "duration": duration,
                "source_fps": source_fps,
                "samples": 1,
                "dataset_json": str(output_root / "dataset.json"),
                "elapsed": 0.0,
                "ram_only": True,
                "source": meta["source"],
            }
            if progress_cb:
                progress_cb({
                    "stage": "extract",
                    "done": 0, "total": total_frames, "pct": 100.0,
                    "fps": 0.0, "eta": 0.0, "reused": False, "done_extract": True,
                    "line": f"RAM mode: {total_frames} frames indexed (no disk extraction) → {output_root}",
                })
            return result
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        finally:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)

    # Stream decoded RGB24 frames via rawvideo pipe.  In source-FPS mode omit
    # the ffmpeg fps filter so every decoded frame is kept (no drops/dupes).
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(video),
        "-map", "0:v:0", "-an", "-sn", "-dn",
    ]
    if not use_source_fps:
        cmd += ["-vf", f"fps={extract_fps:.6f}"]
    if max_frames is not None:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]

    stage = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.extracting.", dir=str(output_root.parent)))
    proc: subprocess.Popen | None = None
    try:
        frames_dir = stage / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_bytes = width * height * 3
        rels: list[str] = []
        t0 = time.time()
        last_report = 0.0
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 2)

        def _abort() -> None:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass

        while True:
            if cancel_event is not None and cancel_event.is_set():
                _abort()
                raise InterruptedError("dataset extraction cancelled by user")
            raw = proc.stdout.read(frame_bytes) if proc.stdout is not None else b""
            if not raw:
                break
            if len(raw) != frame_bytes:
                # Drain partial read until EOF or complete frame.
                buf = bytearray(raw)
                while len(buf) < frame_bytes:
                    more = proc.stdout.read(frame_bytes - len(buf)) if proc.stdout is not None else b""
                    if not more:
                        break
                    buf.extend(more)
                if len(buf) == 0:
                    break
                if len(buf) != frame_bytes:
                    raise RuntimeError(
                        f"ffmpeg produced a truncated frame ({len(buf)}/{frame_bytes} bytes)"
                    )
                raw = bytes(buf)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            idx = len(rels)
            rel = f"frames/frame_{idx:06d}.png"
            Image.fromarray(arr, mode="RGB").save(stage / rel, format="PNG", compress_level=3)
            rels.append(rel)

            if lazy and len(rels) >= lead:
                break

            done = len(rels)
            now = time.time()
            if progress_cb and (now - last_report >= 0.15 or done == 1 or (estimated_total and done >= estimated_total)):
                last_report = now
                elapsed = max(1e-6, now - t0)
                fps_now = done / elapsed
                total = estimated_total or 0
                pct = min(100.0, 100.0 * done / total) if total > 0 else 0.0
                eta = max(0.0, (total - done) / fps_now) if total > 0 and fps_now > 0 else 0.0
                progress_cb({
                    "stage": "extract",
                    "done": done,
                    "total": total,
                    "pct": min(99.0, pct),
                    "fps": fps_now,
                    "eta": eta,
                    "elapsed": elapsed,
                    "reused": False,
                    "line": f"Extracting frames · {done}" + (f"/{total}" if total else "") + f" PNG · {fps_now:.1f} fps",
                })

        if lazy and len(rels) < total_frames:
            # We stopped early by design (lead-in only); stop ffmpeg.
            if proc is not None and proc.poll() is None:
                proc.kill()
            if proc is not None:
                proc.wait()
            proc = None
        stdout_err = b""
        if proc is not None and proc.stderr is not None:
            try:
                stdout_err = proc.stderr.read() or b""
            except Exception:
                stdout_err = b""
        rc = proc.wait() if proc is not None else 0
        proc = None
        if rc != 0 and not (lazy and len(rels) < total_frames):
            msg = stdout_err.decode("utf-8", "replace").strip()
            raise RuntimeError(f"ffmpeg frame extraction failed (exit {rc}): {msg[:500]}")
        if not rels:
            raise DatasetFormatError(f"no frames extracted from video: {video}")

        # If ffmpeg ended before the expected lead/total, trust actual count.
        actual_total = total_frames if lazy else len(rels)
        if lazy and len(rels) < lead:
            actual_total = len(rels)
            total_frames = actual_total
            lead = actual_total
            lazy = False  # nothing left to lazily extract

        meta = {
            "name": f"mosaic-restore-video-{video.stem}",
            "description": f"Frames auto-extracted from {video.name} for spherical training",
            "format": adapter.name,
            "stereo": adapter.spec.stereo,
            "projection": adapter.spec.projection,
            "fov_lon_deg": adapter.spec.lon_fov_deg,
            "fov_lat_deg": adapter.spec.lat_fov_deg,
            "width": width,
            "height": height,
            "fps": extract_fps,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": {
                **fingerprint,
                "duration": duration,
                "source_fps": source_fps,
                "total_frames": actual_total,
            },
            "samples": [
                {
                    "id": f"video_{video.stem}",
                    "meta": {
                        "format": adapter.name,
                        "stereo": adapter.spec.stereo,
                        "projection": adapter.spec.projection,
                        "fov_lon_deg": adapter.spec.lon_fov_deg,
                        "fov_lat_deg": adapter.spec.lat_fov_deg,
                        "width": width,
                        "height": height,
                    },
                    "frames": (
                        [f"frames/frame_{i:06d}.png" for i in range(actual_total)]
                        if lazy
                        else rels
                    ),
                }
            ],
        }
        (stage / "dataset.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        # Validate the staged dataset before replacing any existing cache.
        if lazy:
            # The dataset may list frames that are materialized lazily.
            load_and_validate_dataset(stage, adapter, allow_missing=True)
        else:
            load_and_validate_dataset(stage, adapter)

        if output_root.exists():
            shutil.rmtree(output_root)
        os.replace(stage, output_root)
        elapsed = max(1e-6, time.time() - t0)
        result = {
            "output": str(output_root),
            "video": str(video.resolve()),
            "reused": False,
            "frames": len(rels),
            "total_frames": actual_total,
            "lead_frames": lead if lazy else len(rels),
            "width": width,
            "height": height,
            "fps": extract_fps,
            "format": adapter.name,
            "duration": duration,
            "source_fps": source_fps,
            "samples": 1,
            "dataset_json": str(output_root / "dataset.json"),
            "elapsed": elapsed,
            "source": meta["source"],
        }
        if progress_cb:
            progress_cb({
                "stage": "extract",
                "done": len(rels),
                "total": len(rels),
                "pct": 100.0,
                "fps": len(rels) / elapsed,
                "eta": 0.0,
                "elapsed": elapsed,
                "reused": False,
                "done_extract": True,
                "line": f"Extracted {len(rels)} frames → {output_root} ({width}×{height} @ {extract_fps:g} fps)",
            })
        return result
    except Exception:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
