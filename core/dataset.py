"""Dataset validation and chunk loading for spherical SBS/equirectangular data.

The dataset must declare its projection/stereo format in ``dataset.json``.
Anything that does not match the configured adapter is rejected with
``DatasetFormatError`` (never silently treated as the wrong projection).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .spherical import SphericalRegion


class DatasetFormatError(ValueError):
    """Raised when dataset metadata or frames violate the adapter format."""


@dataclass
class DatasetMeta:
    root: Path
    adapter_name: str
    width: int
    height: int
    fps: float
    samples: list[dict[str, Any]]
    raw: dict[str, Any]


def load_and_validate_dataset(
    root: str | Path,
    adapter: Any,
    *,
    allow_missing: bool = False,
) -> DatasetMeta:
    """Read dataset.json, validate format and first frame dimensions.

    When ``allow_missing`` is True, frame files may be absent; they are
    expected to be materialized on demand from the source video.
    """
    root = Path(root)
    meta_path = root / "dataset.json"
    if not meta_path.is_file():
        raise DatasetFormatError(
            f"dataset metadata not found: {meta_path} (expected dataset.json declaring {adapter.name})"
        )
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetFormatError(f"invalid JSON in {meta_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DatasetFormatError("dataset.json must contain an object")

    # Root validation (format, stereo, projection, FOV, width/height)
    errors = adapter.validate_metadata(raw)
    if errors:
        raise DatasetFormatError("; ".join(errors))
    if "width" not in raw or "height" not in raw:
        raise DatasetFormatError("dataset.json must define width and height")
    try:
        width, height = int(raw["width"]), int(raw["height"])
        adapter.validate_frame_shape((height, width, 3))
    except Exception as exc:
        raise DatasetFormatError(f"invalid dataset dimensions: {exc}") from exc
    fps = float(raw.get("fps", 8.0))
    if not math.isfinite(fps) or fps <= 0:
        raise DatasetFormatError("fps must be positive")
    samples = raw.get("samples")
    if not isinstance(samples, list) or not samples:
        raise DatasetFormatError("dataset.json must contain a non-empty 'samples' list")

    checked_samples: list[dict[str, Any]] = []
    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise DatasetFormatError(f"sample #{idx} must be an object")
        frames = sample.get("frames")
        if not isinstance(frames, list) or not frames:
            raise DatasetFormatError(f"sample #{idx} must have a non-empty 'frames' list")
        sample_meta = sample.get("meta")
        if sample_meta is not None:
            s_errors = adapter.validate_metadata(sample_meta)
            if s_errors:
                raise DatasetFormatError(f"sample #{idx} metadata mismatch: {'; '.join(s_errors)}")
            if "width" in sample_meta and int(sample_meta["width"]) != width:
                raise DatasetFormatError(f"sample #{idx} width mismatch")
            if "height" in sample_meta and int(sample_meta["height"]) != height:
                raise DatasetFormatError(f"sample #{idx} height mismatch")
        frame_paths: list[str] = []
        for rel in frames:
            fp = (root / rel).resolve()
            if not fp.is_file() and not allow_missing:
                raise DatasetFormatError(f"missing frame: {fp}")
            frame_paths.append(rel)
        if not allow_missing:
            # Validate first frame dimensions / channels
            first = root / frame_paths[0]
            try:
                with Image.open(first) as im:
                    if im.size != (width, height):
                        raise DatasetFormatError(
                            f"frame {first.name} is {im.size[0]}x{im.size[1]}, expected {width}x{height}"
                        )
                    if im.mode not in ("RGB", "RGBA"):
                        raise DatasetFormatError(f"frame {first.name} mode {im.mode} is not RGB")
            except DatasetFormatError:
                raise
            except Exception as exc:
                raise DatasetFormatError(f"cannot read frame {first}: {exc}") from exc
        checked_samples.append(
            {"id": str(sample.get("id", f"sample_{idx:03d}")), "frames": frame_paths}
        )

    return DatasetMeta(
        root=root,
        adapter_name=adapter.name,
        width=width,
        height=height,
        fps=fps,
        samples=checked_samples,
        raw=raw,
    )


def _scaled_size(width: int, height: int, max_width: int | None) -> tuple[int, int]:
    """Downscaled frame size preserving aspect ratio, divisible by 4.

    Model encoder/decoder downsamples twice (stride 2 each), so multiples of 4
    avoid padding and keep SBS split exact (new width stays even).
    """
    if not max_width or width <= int(max_width):
        return width, height
    scale = float(max_width) / float(width)
    nw = max(4, (int(max_width) // 4) * 4)
    nh = max(4, int(round(height * scale)))
    nh = max(4, (nh // 4) * 4)
    return nw, nh


def _spherical_resize_rgb(rgb_u8: np.ndarray, nw: int, nh: int, adapter_name: str = "180-sbs-eqr") -> np.ndarray:
    """Resize by spherical sampling (not 2D resize)."""
    import torch
    from adapters import get_adapter
    from core.spherical import sample_erp_torch
    ad = get_adapter(adapter_name)
    h, w = rgb_u8.shape[:2]
    dirs = ad.directions(nh, nw)
    t = torch.from_numpy(np.ascontiguousarray(rgb_u8.astype(np.float32)/255.0).transpose(2,0,1)).unsqueeze(0)
    samp, _ = sample_erp_torch(t, dirs, ad, padding_mode="border")
    out = (samp[0].detach().cpu().numpy().transpose(1,2,0)*255.0).clip(0,255).astype(np.uint8)
    return out


def load_sbs_frames(
    root: Path,
    rel_paths: list[str],
    *,
    max_width: int | None = None,
) -> np.ndarray:
    """Load only the requested frames into float32 RGB [T,H,W,3] in [0,1]."""
    frames = []
    for rel in rel_paths:
        with Image.open(root / rel) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            nw, nh = _scaled_size(rgb.shape[1], rgb.shape[0], max_width)
            if (nw, nh) != (rgb.shape[1], rgb.shape[0]):
                rgb = _spherical_resize_rgb(rgb, nw, nh)
            arr = rgb.astype(np.float32) / 255.0
        frames.append(np.asarray(arr, dtype=np.float32))
    return np.stack(frames, axis=0)


LAZY_LOOKAHEAD_CHUNKS = 3


def _chunk_starts(n: int, chunk_size: int) -> list[int]:
    """Chunk start offsets, mirroring SphericalChunkDataset index building."""
    if n <= chunk_size:
        return [0]
    stride = max(1, chunk_size // 2)
    starts = list(range(0, n - chunk_size + 1, stride))
    if starts[-1] != n - chunk_size:
        starts.append(n - chunk_size)
    return starts


def initial_lead_frames(
    total_frames: int,
    chunk_size: int,
    lookahead: int = LAZY_LOOKAHEAD_CHUNKS,
) -> int:
    """Frame count covered by the first ``lookahead`` chunks.

    The dataset starts with only these frames materialized; later chunks
    are extracted on demand (see ``SphericalChunkDataset``).
    """
    if total_frames <= 0:
        return 0
    chunk_size = max(1, int(chunk_size))
    lookahead = max(1, int(lookahead))
    starts = _chunk_starts(total_frames, chunk_size)
    k = min(lookahead, len(starts))
    lead = max(starts[i] + chunk_size for i in range(k))
    return max(0, min(lead, total_frames))


class SphericalChunkDataset:
    """Chunk dataset for 180° SBS EQR (or other registered spherical format)."""

    def __init__(
        self,
        root: str | Path,
        adapter: Any,
        chunk_size: int = 4,
        *,
        validate: bool = True,
        seed: int = 42,
        max_width: int | None = None,
        ram_cache: bool = False,
        lookahead_chunks: int = 2,
    ) -> None:
        self.root = Path(root)
        self.adapter = adapter
        self.chunk_size = int(chunk_size)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if max_width is not None and int(max_width) < 0:
            raise ValueError("max_width must be positive or None")
        self.max_width = int(max_width) if max_width else None
        self.lookahead_chunks = max(1, int(lookahead_chunks))
        self._ram: dict[int, np.ndarray] = {}
        try:
            self.meta = (
                load_and_validate_dataset(self.root, adapter)
                if validate
                else self._load_unchecked()
            )
        except DatasetFormatError:
            if not validate:
                raise
            # The dataset may be a lazy extraction: dataset.json lists all
            # frames but only a lead-in subset exists on disk.  Reload with
            # allow_missing; missing frames are materialized from the
            # source video when the needed chunk is loaded.
            self.meta = load_and_validate_dataset(self.root, adapter, allow_missing=True)
        self.train_width, self.train_height = _scaled_size(
            self.meta.width, self.meta.height, self.max_width
        )
        self.video_source = (self.meta.raw.get("source") or {}).get("video")
        # RAM cache mode: decode frames from source video into memory,
        # keep sliding window (lookahead), delete used frames to avoid RAM growth.
        self.ram_cache = bool(ram_cache) or bool(self.video_source and not any(
            (self.root / rel).is_file()
            for rel in (self.meta.samples[0]["frames"][:1] if self.meta.samples else [])
        ))
        # If source video is known, prefer RAM mode (no disk wear).
        if self.video_source:
            self.ram_cache = True
        self._index: list[tuple[int, int]] = []
        for si, sample in enumerate(self.meta.samples):
            n = len(sample["frames"])
            if n <= self.chunk_size:
                self._index.append((si, 0))
            else:
                stride = max(1, self.chunk_size // 2)
                starts = list(range(0, n - self.chunk_size + 1, stride))
                if starts[-1] != n - self.chunk_size:
                    starts.append(n - self.chunk_size)
                for st in starts:
                    self._index.append((si, st))
        if not self._index:
            raise DatasetFormatError("dataset has no chunks")
        self.seed = seed

    def _load_unchecked(self) -> DatasetMeta:
        raw = json.loads((self.root / "dataset.json").read_text(encoding="utf-8"))
        return DatasetMeta(
            root=self.root,
            adapter_name=str(raw.get("format", "")),
            width=int(raw["width"]),
            height=int(raw["height"]),
            fps=float(raw.get("fps", 8.0)),
            samples=raw["samples"],
            raw=raw,
        )

    def __len__(self) -> int:
        return len(self._index)

    def _ensure_frames_present(self, rel_paths: list[str], start: int, count: int) -> list[str]:
        """Materialize missing frame files for rel indices [start, start+count).

        Missing frames are extracted from the source video declared in
        dataset.json (lazy on-demand per-chunk extraction).
        Returns the list of relative paths that actually exist (may be
        shorter than requested when the video has fewer frames than
        metadata estimated).
        """
        needed = rel_paths[start : start + count]
        missing = [i for i, rel in enumerate(needed) if not (self.root / rel).is_file()]
        if missing:
            from .video_dataset import extract_video_frame_range

            video = (self.meta.raw.get("source") or {}).get("video")
            if not video:
                raise DatasetFormatError(
                    f"missing frame files (e.g. {self.root / needed[missing[0]]}); "
                    "source video path unknown; cannot materialize"
                )
            first = start + missing[0]
            last = start + missing[-1]
            try:
                extract_video_frame_range(
                    video, self.root, self.adapter, first, last + 1
                )
            except Exception:
                # Best effort: if extraction fails, fall back to whatever exists.
                pass
        available = [rel for rel in needed if (self.root / rel).is_file()]
        if not available:
            # Entire range is beyond actual video length. Use the last
            # frame that exists anywhere in this sample.
            all_existing = [rel for rel in rel_paths if (self.root / rel).is_file()]
            if not all_existing:
                raise DatasetFormatError(
                    f"no frames available for range [{start}, {start + count}) "
                    f"(video may be shorter than dataset metadata)"
                )
            return [all_existing[-1]] * len(needed)
        # If some frames are missing (video shorter than estimated), pad by
        # repeating the last available frame path.
        if len(available) < len(needed):
            available = available + [available[-1]] * (len(needed) - len(available))
        return available

    def _frame_index_from_rel(self, rel: str) -> int | None:
        name = Path(rel).name
        if name.startswith("frame_") and name.endswith(".png"):
            try:
                return int(name[6:-4])
            except ValueError:
                return None
        return None

    def _ensure_ram_frames(self, start: int, count: int, total: int) -> None:
        """Decode needed frames into RAM (sliding window, lookahead k+3 chunks)."""
        if not self.video_source:
            return
        from .video_dataset import decode_video_frame_range

        need_end = min(total, start + count)
        # lookahead: keep frames up to end of chunk (start+count) plus k chunks ahead
        # chunk stride is chunk_size//2; approximate by frames.
        lookahead_frames = self.lookahead_chunks * max(1, self.chunk_size // 2) + self.chunk_size
        window_end = min(total, start + lookahead_frames)
        # decode missing in range [start, window_end)
        to_decode_start = None
        for i in range(start, window_end):
            if i in self._ram:
                if to_decode_start is not None:
                    self._decode_ram_range(to_decode_start, i)
                    to_decode_start = None
                continue
            if to_decode_start is None:
                to_decode_start = i
        if to_decode_start is not None:
            self._decode_ram_range(to_decode_start, window_end)

        # drop frames before current start (already trained/passed)
        for k in list(self._ram.keys()):
            if k < start:
                del self._ram[k]

    def _decode_ram_range(self, start: int, end: int) -> None:
        from .video_dataset import decode_video_frame_range

        if end <= start:
            return
        # decode in chunks to avoid huge single ffmpeg reads
        step = max(8, self.chunk_size * 2)
        i = start
        while i < end:
            j = min(end, i + step)
            # skip if all present
            missing = [x for x in range(i, j) if x not in self._ram]
            if not missing:
                i = j
                continue
            ds = missing[0]
            de = missing[-1] + 1
            try:
                frames = decode_video_frame_range(self.video_source, self.adapter, ds, de)
            except Exception:
                frames = []
            for off, arr in enumerate(frames):
                idx = ds + off
                if idx not in self._ram:
                    self._ram[idx] = arr
            i = j

    def _load_frames_from_ram(self, indices: list[int]) -> np.ndarray:
        frames = []
        last = None
        for idx in indices:
            arr = self._ram.get(idx)
            if arr is None:
                # try nearest existing
                if self._ram:
                    nearest = min(self._ram.keys(), key=lambda k: abs(k - idx))
                    arr = self._ram[nearest]
                elif last is not None:
                    arr = last
                else:
                    # As last resort, try to decode a frame near the requested index.
                    found = None
                    if self.video_source:
                        from .video_dataset import decode_video_frame_range
                        for probe in (idx, max(0, idx - 1), max(0, idx - 2), 0):
                            try:
                                got = decode_video_frame_range(self.video_source, self.adapter, probe, probe + 1)
                            except Exception:
                                got = []
                            if got:
                                self._ram[probe] = got[0]
                                found = got[0]
                                break
                    if found is None:
                        raise DatasetFormatError(f"frame {idx} not available in RAM cache")
                    arr = found
            # resize if needed (spherical sampling)
            rgb = np.asarray(arr, dtype=np.uint8)
            h, w = rgb.shape[:2]
            nw, nh = _scaled_size(w, h, self.max_width)
            if (nw, nh) != (w, h):
                rgb = _spherical_resize_rgb(rgb, nw, nh, self.adapter_name)
            frames.append((rgb.astype(np.float32) / 255.0))
            last = arr
        return np.stack(frames, axis=0)

    def sample(self, idx: int) -> dict[str, Any]:
        si, start = self._index[idx % len(self._index)]
        info = self.meta.samples[si]
        rel_paths = info["frames"]
        n = len(rel_paths)
        T = self.chunk_size
        # Lazy per-chunk decode: never cache whole samples (a 200-frame 4K
        # sample in float32 would be >20 GB host RAM).
        if n < T:
            if self.ram_cache and self.video_source:
                self._ensure_ram_frames(0, n, n)
                chunk = self._load_frames_from_ram(list(range(0, n)))
                # drop all beyond loaded range (keep small)
                keep = set(range(0, min(n, 0 + self.lookahead_chunks * max(1, self.chunk_size // 2) + self.chunk_size)))
                for k in list(self._ram.keys()):
                    if k not in keep:
                        del self._ram[k]
            else:
                avail = self._ensure_frames_present(rel_paths, 0, n)
                chunk = load_sbs_frames(self.root, avail, max_width=self.max_width)
            pad = np.repeat(chunk[-1:], T - n, axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
            start = 0
        else:
            if self.ram_cache and self.video_source:
                self._ensure_ram_frames(start, T, n)
                chunk = self._load_frames_from_ram(list(range(start, start + T)))
                # Aggressively drop frames that are no longer needed.
                # Keep only current chunk + lookahead window.
                keep_lo = start
                keep_hi = min(n, start + self.lookahead_chunks * max(1, self.chunk_size // 2) + self.chunk_size)
                for k in list(self._ram.keys()):
                    if k < keep_lo or k >= keep_hi:
                        del self._ram[k]
            else:
                avail = self._ensure_frames_present(rel_paths, start, T)
                chunk = load_sbs_frames(
                    self.root, rel_paths[start : start + T], max_width=self.max_width
                )
        # Validate shape against adapter (reject non-SBS/wrong sizes)
        self.adapter.validate_frame_shape(tuple(chunk.shape))
        return {
            "sample_id": info["id"],
            "frames": chunk,  # numpy float32 [T,H,W,3] SBS (downscaled if max_width)
            "start": int(start),
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.sample(idx)
        import torch

        item = dict(item)
        item["frames"] = torch.from_numpy(np.ascontiguousarray(item["frames"]))
        return item
