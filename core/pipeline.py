"""Streaming spherical-first inference pipeline and video probe.

Flow (all spatial operations are on the sphere):
  ffmpeg decode -> chunk frames -> adapter splits eyes -> spherical directions
  -> unified chunk model (mask + full-eye restoration) -> predicted masks mapped
  to spherical regions -> spherical tangent ROI patches -> patch restorer ->
  spherical reprojection + feather + color match -> spherical seam blending ->
  adapter combines eyes -> ffmpeg encode (audio/metadata/color preserved).

Video is streamed chunk-by-chunk through pipes; a full 6K/8K clip is never
loaded into RAM.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable

import numpy as np

from adapters import AdapterError, default_adapter, get_adapter
from .env import empty_cache, is_oom, select_device
from .model import ModelConfig, UnifiedChunkModel
from .spherical import (
    SphericalRegion,
    angles_from_dirs,
    angular_distance,
    extract_tangent_patch_torch,
    normalize,
    sample_erp_torch,
    seam_weight_map,
    smoothstep,
    tangent_patch_directions,
)


class VideoFormatError(ValueError):
    """Raised when video metadata/geometry does not match the adapter."""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class InferConfig:
    format: str = "180-sbs-eqr"
    chunk_size: int = 4
    tile_size: int = 128
    mask_threshold: float = 0.5
    margin_deg: float = 1.5
    feather_deg: float = 2.0
    color_match: bool = True
    seam_keep: float = 0.25
    precision: str = "fp32"
    device: str = "auto"
    checkpoint: str | None = None
    codec: str = "libx264"
    preset: str = "medium"
    crf: int = 18
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    min_region_pixels: int = 16
    min_regions: int = 1
    max_regions: int = 100
    mask_threshold_fixed: bool = False
    expected_regions_per_eye: int = 0  # 0=auto
    mask_mode: str = "auto"  # auto|model|heuristic
    save_preview: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "InferConfig":
        data = dict(data or {})
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


# ---------------------------------------------------------------------------
# ffprobe / metadata
# ---------------------------------------------------------------------------
def _parse_fps(value: str | int | float | None) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s or s == "0/0":
        return 0.0
    if "/" in s:
        try:
            num, den = s.split("/", 1)
            if float(den) == 0:
                return 0.0
            return float(num) / float(den)
        except Exception:
            return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0


def ffprobe_json(path: str | Path) -> dict[str, Any]:
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe is not installed")
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {res.stderr.strip()[:400]}")
    return json.loads(res.stdout or "{}")


def _tag_dict(*sources: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for src in sources:
        if not isinstance(src, dict):
            continue
        for k, v in src.items():
            out[str(k).lower()] = str(v)
    return out


def probe_video(path: str | Path, adapter: Any | None = None, strict_format: bool = False) -> dict[str, Any]:
    """Probe a video and validate declared spherical format metadata."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"input video not found: {path}")
    raw = ffprobe_json(path)
    streams = raw.get("streams", []) or []
    fmt = raw.get("format", {}) or {}
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if vstream is None:
        raise VideoFormatError(f"no video stream in {path}")
    width = int(vstream.get("width", 0))
    height = int(vstream.get("height", 0))
    fps = _parse_fps(vstream.get("avg_frame_rate")) or _parse_fps(vstream.get("r_frame_rate")) or 30.0
    duration = float(fmt.get("duration") or vstream.get("duration") or 0.0) or 0.0
    tags = _tag_dict(fmt.get("tags"), vstream.get("tags"))
    nb_frames_raw = vstream.get("nb_frames")
    total_frames = int(nb_frames_raw) if str(nb_frames_raw or "").isdigit() else None

    # Build adapter metadata only from explicitly declared fields.
    adapter_meta: dict[str, Any] = {}
    for key in ("format", "stereo", "projection"):
        if key in tags:
            adapter_meta[key] = tags[key]
    fov_map = {"fov_lon_deg": "fov_lon_deg", "fov_lon": "fov_lon_deg", "lon_fov_deg": "fov_lon_deg",
               "fov_lat_deg": "fov_lat_deg", "fov_lat": "fov_lat_deg", "lat_fov_deg": "fov_lat_deg"}
    for tag_key, meta_key in fov_map.items():
        if tag_key in tags:
            try:
                adapter_meta[meta_key] = float(tags[tag_key])
            except ValueError:
                pass
    if "width" not in adapter_meta:
        adapter_meta["width"] = width
        adapter_meta["height"] = height
    if adapter is not None and adapter_meta:
        declared_format = "format" in adapter_meta
        errors = adapter.validate_metadata(adapter_meta)
        # width/height validation is also reported; only treat geometry separately
        fmt_errors = [e for e in errors if not e.startswith("invalid width/height")]
        if fmt_errors and (declared_format or strict_format):
            raise VideoFormatError(
                f"video {path.name} does not match adapter {adapter.name}: {'; '.join(fmt_errors)}"
            )
        if fmt_errors:
            adapter_meta["_validation_warnings"] = fmt_errors

    info: dict[str, Any] = {
        "path": str(path),
        "width": width,
        "height": height,
        "fps": fps,
        "duration": duration,
        "total_frames": total_frames,
        "video_codec": vstream.get("codec_name"),
        "pix_fmt": vstream.get("pix_fmt"),
        "bit_rate": fmt.get("bit_rate") or vstream.get("bit_rate"),
        "color_space": vstream.get("color_space"),
        "color_transfer": vstream.get("color_transfer"),
        "color_primaries": vstream.get("color_primaries"),
        "color_range": vstream.get("color_range"),
        "audio": None
        if astream is None
        else {
            "codec": astream.get("codec_name"),
            "channels": astream.get("channels"),
            "sample_rate": astream.get("sample_rate"),
            "bit_rate": astream.get("bit_rate"),
        },
        "format": fmt.get("format_name"),
        "tags": tags,
        "adapter_meta": {k: v for k, v in adapter_meta.items() if not k.startswith("_")},
    }
    if adapter is not None:
        info["declared_format_matches"] = not adapter.validate_metadata(adapter_meta)
    return info


# ---------------------------------------------------------------------------
# Spherical region extraction (no flat 2-D mask painting)
# ---------------------------------------------------------------------------
def _components_with_wrap(mask: np.ndarray, wrap_lon: bool) -> tuple[np.ndarray, int]:
    """Label connected components on spherical carrier (lon wrap), BFS."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or labels[y, x]:
                continue
            cur += 1
            stack = [(y, x)]
            labels[y, x] = cur
            while stack:
                cy, cx = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1,1), (1,-1), (-1,1), (-1,-1)):
                    ny, nx = cy + dy, cx + dx
                    if ny < 0 or ny >= h:
                        continue
                    if wrap_lon:
                        nx %= w
                    elif nx < 0 or nx >= w:
                        continue
                    if mask[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = cur
                        stack.append((ny, nx))
    n = cur + 1
    if not wrap_lon or labels.shape[1] < 2:
        return labels, int(labels.max()) + 1
    # Union-find over seam-touching labels.
    max_label = int(labels.max())
    parent = list(range(max_label + 1))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    h, w = labels.shape
    for y in range(h):
        left, right = labels[y, 0], labels[y, w - 1]
        if left > 0 and right > 0:
            union(left, right)
    remap = np.zeros_like(labels)
    roots: dict[int, int] = {}
    for lab in range(1, max_label + 1):
        r = find(lab)
        if r not in roots:
            roots[r] = len(roots) + 1
        remap[labels == lab] = roots[r]
    return remap, len(roots) + 1


def extract_regions_spherical(
    coverage: np.ndarray,
    dirs: np.ndarray,
    adapter: Any,
    *,
    min_pixels: int = 16,
    margin_deg: float = 1.5,
    max_regions: int = 20,
) -> list[SphericalRegion]:
    """Convert a predicted ERP mask carrier into spherical cap descriptors.

    The thresholded mask is intersected with the adapter's valid spherical
    domain, connected components are computed, and each component becomes a
    spherical cap whose centre is the normalised mean direction and whose
    angular radius encloses the component plus a spherical margin.
    """
    valid = adapter.in_domain(dirs)
    m = np.asarray(coverage, dtype=bool) & valid
    if not m.any():
        return []
    labels, count = _components_with_wrap(m, adapter.wrap_lon)
    regions: list[tuple[int, SphericalRegion]] = []
    margin = math.radians(max(0.0, margin_deg))
    for lab in range(1, count):
        ys, xs = np.nonzero(labels == lab)
        if len(ys) < min_pixels:
            continue
        pix_dirs = dirs[ys, xs].astype(np.float64)
        center = normalize(pix_dirs.mean(axis=0))
        ang = angular_distance(center[None, :], pix_dirs)
        radius = float(np.percentile(ang, 98.0)) + margin
        radius = float(np.clip(radius, math.radians(0.5), math.radians(85.0)))
        regions.append((len(ys), SphericalRegion(center=center, rx=radius, ry=radius, kind="cap")))
    regions.sort(key=lambda item: item[0], reverse=True)
    return [r for _, r in regions[:max_regions]]


# ---------------------------------------------------------------------------
# Spherical patch refinement & compositing for one eye
# ---------------------------------------------------------------------------
def _safe_grid_sample(src, grid, **kwargs):
    import torch.nn.functional as F
    return F.grid_sample(src, grid, **kwargs)


def _sample_mask_torch(image: Any, dirs: np.ndarray, adapter: Any):
    """Sample a 2-D mask [H,W] at directions (returns [n,m] float)."""
    import torch
    import torch.nn.functional as F

    h, w = image.shape[-2], image.shape[-1]
    grid_np, valid = adapter.normalized_coords(dirs)
    grid = torch.as_tensor(grid_np.astype(np.float32), device=image.device).unsqueeze(0)
    src = image.reshape(1, 1, h, w).float()
    out = _safe_grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.squeeze(0).squeeze(0), valid


def refine_eye_with_patches(
    x_eye: Any,
    restored: Any,
    mask_prob: Any,
    dirs: np.ndarray,
    adapter: Any,
    model: UnifiedChunkModel,
    cfg: InferConfig,
    device: str,
    use_amp: bool,
) -> tuple[Any, dict[str, Any] | None]:
    """Spherical ROI patch extraction/restoration/reprojection for one chunk.

    x_eye, restored, mask_prob: torch [T,3,h,w], [T,3,h,w], [T,h,w] on device.
    Returns (refined [T,3,h,w], preview dict or None).
    """
    import torch
    import torch.nn.functional as F

    t_count, _, h, w = x_eye.shape
    valid_np = adapter.in_domain(dirs)
    valid_t = torch.as_tensor(valid_np, dtype=torch.float32, device=device)
    feather = math.radians(max(0.0, cfg.feather_deg))
    preview: dict[str, Any] | None = None
    patch_size = int(max(8, cfg.tile_size))

    for t in range(t_count):
        prob_t = mask_prob[t].detach().float()
        cov = (prob_t > cfg.mask_threshold).cpu().numpy() & valid_np
        regions = extract_regions_spherical(
            cov, dirs, adapter,
            min_pixels=max(1, cfg.min_region_pixels),
            margin_deg=cfg.margin_deg,
            max_regions=max(1, cfg.max_regions),
        )
        for region in regions:
            p_dirs = tangent_patch_directions(
                region.center, region.rx, region.ry, patch_size, region.rotation
            )
            patch, p_valid, _ = extract_tangent_patch_torch(
                x_eye[t], adapter, region, patch_size, padding_mode="border"
            )
            sx_p, sy_p, front_p = region.patch_uv(p_dirs)
            inside_p = (front_p & (sx_p * sx_p + sy_p * sy_p <= 1.0) & p_valid.cpu().numpy())
            if inside_p.sum() < 4:
                continue
            mask_t = torch.as_tensor(inside_p, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
            valid_t_p = torch.as_tensor(np.asarray(p_valid.cpu().numpy(), dtype=bool), dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
            patch_b = patch.unsqueeze(0).float()
            with torch.no_grad():
                ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp and device == "cuda")
                with ctx:
                    restored_patch = model.restore_patch(patch_b, mask_t, valid_t_p)
            restored_patch = restored_patch.float().clamp(0.0, 1.0)

            # Reproject the tangent patch back onto the sphere via exact inverse mapping.
            sx, sy, front = region.patch_uv(dirs)
            rho = np.sqrt(sx * sx + sy * sy)
            inside = front & (rho <= 1.0) & valid_np
            if not inside.any():
                continue
            grid_np = np.stack([sx, sy], axis=-1).astype(np.float32)
            grid = torch.as_tensor(grid_np, device=device).unsqueeze(0)
            proj = F.grid_sample(
                restored_patch, grid, mode="bilinear", padding_mode="border", align_corners=False
            ).squeeze(0)  # [3,h,w]

            # Color match on the sphere (statistics over valid spherical ROI pixels).
            cur = restored[t].float()
            if cfg.color_match:
                m_t = torch.as_tensor(inside, device=device)
                for c in range(3):
                    p_vals = proj[c][m_t]
                    t_vals = cur[c][m_t]
                    if p_vals.numel() > 1:
                        pm, ps = p_vals.mean(), p_vals.std(unbiased=False)
                        tm, ts = t_vals.mean(), t_vals.std(unbiased=False)
                        if float(ps) > 1e-4 and float(ts) > 1e-4:
                            proj[c] = (proj[c] - pm) / ps * ts + tm
            proj = proj.clamp(0.0, 1.0)

            # Spherical feather: angular distance from the cap boundary.
            edge_ang = (1.0 - np.clip(rho, 0.0, 1.0)) * min(region.rx, region.ry)
            alpha_np = smoothstep(0.0, max(feather, 1e-5), edge_ang) * inside.astype(np.float64)
            alpha = torch.as_tensor(alpha_np, dtype=torch.float32, device=device).unsqueeze(0)
            merged_t = cur * (1.0 - alpha) + proj * alpha
            restored[t] = merged_t.clamp(0.0, 1.0)

            if preview is None or len(regions) > 0:
                # Keep the last region of the last frame for visual inspection.
                if t == t_count - 1:
                    pv = (proj.detach().cpu().numpy().transpose(1, 2, 0) * 255.0).round().clip(0, 255).astype(np.uint8)
                    preview = {
                        "mask": (cov.astype(np.uint8) * 255),
                        "spherical_patch": (restored_patch[0].detach().cpu().numpy().transpose(1, 2, 0) * 255.0).round().clip(0, 255).astype(np.uint8),
                        "restored": pv,
                        "region": region.to_dict(),
                    }
        if preview is not None and t == t_count - 1 and "frame" not in preview:
            preview["frame"] = (restored[t].detach().cpu().numpy().transpose(1, 2, 0) * 255.0).round().clip(0, 255).astype(np.uint8)
            preview["orig_frame"] = (x_eye[t].detach().cpu().numpy().transpose(1, 2, 0) * 255.0).round().clip(0, 255).astype(np.uint8)
    return restored, preview


def spherical_seam_blend(
    restored: Any,
    original: Any,
    dirs: np.ndarray,
    adapter: Any,
    seam_keep: float,
) -> Any:
    """Feather restoration toward the original near spherical domain seams."""
    import torch

    valid = adapter.in_domain(dirs)
    lon, lat = angles_from_dirs(dirs)
    lat_edge = np.maximum(0.0, adapter.lat_span / 2.0 - np.abs(lat))
    if adapter.wrap_lon:
        lon_edge = np.maximum(0.0, np.pi - np.abs(lon))
    else:
        lon_edge = np.maximum(0.0, adapter.lon_span / 2.0 - np.abs(lon))
    edge = np.minimum(lat_edge, lon_edge)
    keep = float(np.clip(seam_keep, 0.0, 1.0)) * np.exp(-edge / 0.10)
    keep = keep * valid.astype(np.float64)
    a = torch.as_tensor(keep, dtype=restored.dtype, device=restored.device).unsqueeze(0).unsqueeze(0)
    # Outside the spherical domain, never modify pixels.
    v = torch.as_tensor(valid, dtype=restored.dtype, device=restored.device).unsqueeze(0).unsqueeze(0)
    blended = restored * (1.0 - a) + original * a
    return torch.where(v > 0.5, blended, original)


# ---------------------------------------------------------------------------
# Model loading / precision
# ---------------------------------------------------------------------------
def load_checkpoint_model(checkpoint: str | Path, device: str, fallback_cfg: dict[str, Any] | None = None) -> tuple[UnifiedChunkModel, dict[str, Any]]:
    import torch

    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt and "model_config" in ckpt:
        model_cfg = ModelConfig.from_dict(ckpt["model_config"])
        state = ckpt["model"]
        meta = ckpt
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        model_cfg = ModelConfig.from_dict((fallback_cfg or {}).get("model", {}))
        state = ckpt["state_dict"]
        meta = ckpt
    else:
        raise ValueError(f"unrecognized checkpoint format in {ckpt_path}")
    model = UnifiedChunkModel(model_cfg)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, meta


def _is_gfx1103() -> bool:
    """Best-effort detection for AMD gfx1103 (RDNA3 iGPU)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        name = (torch.cuda.get_device_name(0) or "").lower()
        if "gfx1103" in name:
            return True
        props = torch.cuda.get_device_properties(0)
        arch = str(getattr(props, "gcnArchName", "") or "").lower()
        return "gfx1103" in arch
    except Exception:
        return False


def _resolve_precision(precision: str, device: str) -> tuple[str, bool]:
    """Return (resolved_precision, use_amp)."""
    p = (precision or "fp32").lower()
    if device != "cuda":
        return "fp32", False
    gfx1103 = _is_gfx1103()
    # default fp32 for stability (especially gfx1103)
    if p in ("auto",):
        return "fp32", False
    if p in ("bf16", "bfloat16"):
        return ("fp32", False) if gfx1103 else ("bf16", True)
    if p in ("fp16", "float16"):
        return "fp16", True
    return "fp32", False


# ---------------------------------------------------------------------------
# ffmpeg streaming
# ---------------------------------------------------------------------------
class FFmpegChunkReader:
    def __init__(self, path: str | Path, width: int, height: int, source_width: int | None = None, source_height: int | None = None):
        self.width = int(width)
        self.height = int(height)
        self.frame_bytes = self.width * self.height * 3
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn"]
        if source_width and source_height and (source_width != self.width or source_height != self.height):
            cmd += ["-vf", f"scale={self.width}:{self.height}:flags=bicubic"]
        cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        self.cmd = cmd
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "FFmpegChunkReader":
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.frame_bytes * 2)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(ignore_errors=exc_type is not None)

    def _read_exact(self, n: int) -> bytes:
        assert self.proc is not None and self.proc.stdout is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    def chunks(self, chunk_size: int):
        chunk_size = max(1, int(chunk_size))
        frames: list[np.ndarray] = []
        while True:
            raw = self._read_exact(self.frame_bytes)
            if len(raw) == 0:
                break
            if len(raw) != self.frame_bytes:
                raise RuntimeError(f"ffmpeg produced a truncated frame ({len(raw)}/{self.frame_bytes} bytes)")
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3).copy()
            frames.append(frame)
            if len(frames) >= chunk_size:
                yield np.stack(frames, axis=0)
                frames = []
        if frames:
            yield np.stack(frames, axis=0)

    def close(self, ignore_errors: bool = False) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            _, err = self.proc.communicate(timeout=30)
        except Exception:
            self.proc.kill()
            _, err = self.proc.communicate()
        rc = self.proc.returncode
        self.proc = None
        if rc not in (0, None) and not ignore_errors:
            msg = (err or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(f"ffmpeg decode failed (exit {rc}): {msg[:500]}")


def _color_args(info: dict[str, Any]) -> list[str]:
    args: list[str] = []
    cs = info.get("color_space")
    if cs and cs not in ("unknown", "reserved"):
        allowed = {"bt709", "bt470bg", "smpte170m", "bt2020nc", "bt2020c", "smpte240m", "fcc"}
        if cs in allowed:
            args += ["-colorspace", cs]
    prim = info.get("color_primaries")
    if prim and prim not in ("unknown", "reserved"):
        args += ["-color_primaries", prim]
    trc = info.get("color_transfer")
    if trc and trc not in ("unknown", "reserved"):
        args += ["-color_trc", trc]
    rng = info.get("color_range")
    if rng in ("tv", "pc"):
        args += ["-color_range", rng]
    return args


def _encoder_cmd(
    output: str | Path,
    source: str | Path,
    width: int,
    height: int,
    fps: float,
    codec: str,
    preset: str,
    crf: int,
    info: dict[str, Any],
) -> list[str]:
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0",
    ]
    has_audio = info.get("audio") is not None
    if has_audio:
        cmd += ["-i", str(source), "-map", "0:v:0", "-map", "1:a:0?"]
    else:
        cmd += ["-map", "0:v:0"]
    # Input 0 is the rawvideo pipe; input 1 is the original clip carrying
    # container metadata/chapters/stream metadata.
    cmd += ["-map_metadata", "1", "-map_chapters", "1", "-map_metadata:s:v:0", "1:s:v:0"]
    if has_audio:
        cmd += ["-map_metadata:s:a:0", "1:s:a:0"]
    cmd += ["-c:v", codec]
    if codec in ("libx264", "libx265"):
        cmd += ["-preset", preset, "-crf", str(crf)]
    cmd += ["-pix_fmt", "yuv420p"] + _color_args(info)
    if has_audio:
        acodec = str((info.get("audio") or {}).get("codec") or "")
        ext = Path(output).suffix.lower()
        if (ext == ".mp4" and acodec in ("aac", "mp3", "alac")) or (ext == ".mkv" and acodec) or (ext == ".webm" and acodec in ("opus", "vorbis")):
            cmd += ["-c:a", "copy"]
        else:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    if Path(output).suffix.lower() in (".mp4", ".mov", ".m4v"):
        cmd += ["-movflags", "+faststart+use_metadata_tags"]
    cmd += [str(output)]
    return cmd


# ---------------------------------------------------------------------------
# Main inference
# ---------------------------------------------------------------------------
def _pad8(x: int, maxv: int) -> int:
    return min(maxv, ((x + 7) // 8) * 8)


def _component_boxes(mask: np.ndarray, margin_ratio: float = 0.35, margin_min: int = 12, max_boxes: int = 20,
                     dirs: np.ndarray | None = None, adapter: Any = None) -> list[tuple[int,int,int,int]]:
    """Return variable-size bboxes from spherical regions (no 2D connected-components)."""
    h, w = mask.shape
    boxes = []
    if dirs is not None and adapter is not None:
        regs = extract_regions_spherical((mask>0).astype(np.uint8), dirs, adapter, min_pixels=16, margin_deg=0.0, max_regions=max_boxes)
        for r in regs:
            # project spherical region bbox via sampled boundary directions
            angs = []
            for a in (r.rx, r.ry):
                angs.append(a)
            # sample points around region center
            pts = []
            for da in np.linspace(-r.rx*1.2, r.rx*1.2, 12):
                for db in np.linspace(-r.ry*1.2, r.ry*1.2, 12):
                    # local tangent offset
                    d = r.center.copy()
                    # build local basis
                    up = np.array([0.0,0.0,1.0])
                    right = np.cross(up, d); nr=np.linalg.norm(right)
                    if nr < 1e-6: right = np.array([1.0,0.0,0.0])
                    else: right = right/nr
                    up2 = np.cross(d, right)
                    v = d + right*math.tan(da) + up2*math.tan(db)
                    v = v / (np.linalg.norm(v)+1e-9)
                    pts.append(v)
            pts = np.array(pts)
            grid_np, vmask = adapter.normalized_coords(pts.reshape(-1,1,3))
            xs = ((grid_np[...,0].reshape(-1)+1)*0.5*(w-1))
            ys = ((grid_np[...,1].reshape(-1)+1)*0.5*(h-1))
            ok = vmask.reshape(-1) & np.isfinite(xs) & np.isfinite(ys)
            if not np.any(ok):
                continue
            xs = xs[ok]; ys = ys[ok]
            bw = float(xs.max()-xs.min()+1); bh = float(ys.max()-ys.min()+1)
            mx = max(margin_min, int(bw * margin_ratio))
            my = max(margin_min, int(bh * margin_ratio))
            x0 = max(0, int(xs.min()) - mx); x1 = min(w, int(xs.max()) + 1 + mx)
            y0 = max(0, int(ys.min()) - my); y1 = min(h, int(ys.max()) + 1 + my)
            x1 = max(x0 + 8, _pad8(x1 - x0, w - x0) + x0)
            y1 = max(y0 + 8, _pad8(y1 - y0, h - y0) + y0)
            x1 = min(w, x1); y1 = min(h, y1)
            if x1-x0>=8 and y1-y0>=8:
                boxes.append((x0,y0,x1,y1,int(np.sum(ok))))
    else:
        # fallback: use spherical-style bounding from mask coords via angle map
        ys_idx, xs_idx = np.where(mask > 0)
        if len(xs_idx) == 0:
            return []
        x0,y0,x1,y1 = int(xs_idx.min()), int(ys_idx.min()), int(xs_idx.max())+1, int(ys_idx.max())+1
        bw, bh = x1-x0, y1-y0
        mx = max(margin_min, int(bw * margin_ratio)); my = max(margin_min, int(bh * margin_ratio))
        x0=max(0,x0-mx); y0=max(0,y0-my); x1=min(w,x1+mx); y1=min(h,y1+my)
        x1=max(x0+8,_pad8(x1-x0,w-x0)+x0); y1=max(y0+8,_pad8(y1-y0,h-y0)+y0)
        boxes=[(x0,y0,min(w,x1),min(h,y1),int(len(xs_idx)))]
    boxes.sort(key=lambda b: b[4], reverse=True)
    boxes = [(x0,y0,x1,y1) for x0,y0,x1,y1,_ in boxes[:max_boxes]]
    merged = []
    for b in boxes:
        x0,y0,x1,y1 = b
        changed = True
        while changed:
            changed = False
            keep = []
            for mbox in merged:
                mx0,my0,mx1,my1 = mbox
                inter = not (x1 <= mx0 or mx1 <= x0 or y1 <= my0 or my1 <= y0)
                if inter:
                    x0,y0,x1,y1 = min(x0,mx0),min(y0,my0),max(x1,mx1),max(y1,my1)
                    changed = True
                else:
                    keep.append(mbox)
            merged = keep
        merged.append((x0,y0,x1,y1))
    out = []
    for x0,y0,x1,y1 in merged:
        x1 = min(w, max(x0+8, _pad8(x1-x0, w-x0)+x0))
        y1 = min(h, max(y0+8, _pad8(y1-y0, h-y0)+y0))
        out.append((x0,y0,x1,y1))
    return out


def _count_mask_regions(mask_bin: np.ndarray, adapter: Any, min_pixels: int = 16, max_regions: int = 100) -> int:
    # spherical region count on downscaled mask
    H, W = mask_bin.shape
    ds = max(1, min(8, H // 120 if H > 120 else 1))
    m = (mask_bin[::ds, ::ds] > 0)
    if not m.any():
        return 0
    dirs = adapter.directions(m.shape[0], m.shape[1])
    regs = extract_regions_spherical(m.astype(np.float32), dirs, adapter, min_pixels=max(4, min_pixels // max(1, ds * ds)), margin_deg=3.0, max_regions=max_regions)
    return len(regs)


def _select_threshold_for_regions(score: np.ndarray, valid_np: np.ndarray, adapter: Any, *, min_regions: int, max_regions: int, default_thr: float, fixed: bool, min_pixels: int = 16) -> float:
    if fixed:
        return float(default_thr)
    lo = max(1, int(min_regions))
    hi = max(lo, int(max_regions))
    ds = max(1, min(8, score.shape[0] // 120 if score.shape[0] > 120 else 1))
    s = score[::ds, ::ds]
    v = valid_np[::ds, ::ds]
    h2, w2 = s.shape
    mid = w2 // 2
    # evaluate per-eye balance (SBS: left/right should be similar)
    def count_eye(sl):
        m = ((s[:, sl] >= 0) & v[:, sl])  # placeholder shape
        return m
    best_thr = float(default_thr)
    best_score = None
    for thr in [0.5,0.45,0.4,0.35,0.3,0.25,0.22,0.2,0.18,0.16,0.15,0.12,0.1,0.08,0.05]:
        mask = (s >= thr) & v
        nL = _count_mask_regions(mask[:, :mid], adapter, min_pixels=max(4, min_pixels // (ds * ds)), max_regions=hi + 10)
        nR = _count_mask_regions(mask[:, mid:], adapter, min_pixels=max(4, min_pixels // (ds * ds)), max_regions=hi + 10)
        n = max(nL, nR)
        in_range = (lo <= nL <= hi) and (lo <= nR <= hi)
        dist = (0 if lo <= nL <= hi else min(abs(nL-lo), abs(nL-hi))) + (0 if lo <= nR <= hi else min(abs(nR-lo), abs(nR-hi)))
        imbalance = abs(nL - nR)
        center = (lo + hi) / 2
        key = (0 if in_range else 1, dist, imbalance, abs(((nL+nR)/2) - center), -thr)
        if best_score is None or key < best_score:
            best_score = key
            best_thr = thr
    return float(best_thr)


def _heuristic_mosaic_mask(frame_rgb: np.ndarray, min_area: int = 64, adapter: Any = None) -> np.ndarray:
    """Spherical mosaic detector: project each eye to S2, then scan by moving on sphere surface."""
    import torch
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    img = frame_rgb.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    ad = adapter or default_adapter
    eyes = ad.split_eyes(img)
    out_eyes = []
    for eye in eyes:
        eh, ew = eye.shape[:2]
        # scan over sphere surface in parallel on GPU: split hemisphere by lat/lon grid sized by hardware
        hs = min(eh, 720)
        ws = min(ew, 1440)
        if torch.cuda.is_available():
            try:
                free = int(torch.cuda.mem_get_info()[0])
                # ~3-4GB free -> keep 720x1440, less -> smaller grid
                if free < 2 * 1024**3:
                    hs, ws = min(eh, 360), min(ew, 720)
                elif free < 4 * 1024**3:
                    hs, ws = min(eh, 540), min(ew, 1080)
            except Exception:
                pass
        dirs = ad.directions(hs, ws).astype(np.float64)
        valid = ad.in_domain(dirs)
        eye_t = torch.from_numpy(np.ascontiguousarray(eye.transpose(2,0,1))).unsqueeze(0).to(dev)
        samp, _ = sample_erp_torch(eye_t, dirs, ad, padding_mode="border")
        rgb = samp[0]
        valid_t = torch.as_tensor(valid.astype(np.float32), device=dev).unsqueeze(0)

        # local spherical basis at each surface point: move along kinh/vĩ on sphere surface
        n = torch.as_tensor(dirs, device=dev, dtype=torch.float32)
        up = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).view(1,1,3)
        east = torch.cross(up.expand_as(n), n, dim=-1)   # hướng vĩ tuyến (tăng kinh độ)
        east_norm = torch.linalg.norm(east, dim=-1, keepdim=True)
        small = east_norm.squeeze(-1) < 1e-5
        if small.any():
            up2 = torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float32).view(1,1,3)
            east_alt = torch.cross(up2.expand_as(n), n, dim=-1)
            east = torch.where(small.unsqueeze(-1), east_alt, east)
            east_norm = torch.linalg.norm(east, dim=-1, keepdim=True)
        east = east / torch.clamp(east_norm, min=1e-6)
        north = torch.cross(n, east, dim=-1)             # hướng kinh tuyến (tăng vĩ độ)
        north = north / torch.clamp(torch.linalg.norm(north, dim=-1, keepdim=True), min=1e-6)

        score = torch.zeros((1, hs, ws), dtype=torch.float32, device=dev)

        def sample_at_surface(step_lon: float, step_lat: float):
            # geodesic move on sphere surface along kinh/vĩ directions: n*cos(r) + t*sin(r)
            r = math.sqrt(step_lon*step_lon + step_lat*step_lat)
            if r < 1e-8:
                dirs_n = dirs
            else:
                t = east * (step_lon / r) + north * (step_lat / r)
                dn = n * math.cos(r) + t * math.sin(r)
                dn = dn / torch.clamp(torch.linalg.norm(dn, dim=-1, keepdim=True), min=1e-6)
                dirs_n = dn.detach().cpu().numpy().astype(np.float64)
            samp_n, valid_n = sample_erp_torch(eye_t, dirs_n, ad, padding_mode="border")
            return samp_n[0], valid_n.to(dev).float().unsqueeze(0)

        for cell_deg in (0.8, 1.2, 1.8):
            d = math.radians(cell_deg)
            kin_vi_scores = []
            for dlon_s, dlat_s in [(d, 0.0), (0.0, d)]:  # dọc vĩ tuyến / dọc kinh tuyến
                c0 = rgb
                c1, v1 = sample_at_surface(dlon_s, dlat_s)
                c2, v2 = sample_at_surface(dlon_s*2, dlat_s*2)
                cm1, vm1 = sample_at_surface(-dlon_s, -dlat_s)
                v = v1*v2*vm1

                u0a,_ = sample_at_surface(dlon_s*0.15, dlat_s*0.15)
                u1a,_ = sample_at_surface(dlon_s+dlon_s*0.15, dlat_s+dlat_s*0.15)
                u2a,_ = sample_at_surface(dlon_s*2+dlon_s*0.15, dlat_s*2+dlat_s*0.15)
                um1a,_ = sample_at_surface(-dlon_s+dlon_s*0.15, -dlat_s+dlat_s*0.15)
                same0 = 1.0 - torch.clamp(torch.mean(torch.abs(c0-u0a), dim=0, keepdim=True)*28.0,0,1)
                same1 = 1.0 - torch.clamp(torch.mean(torch.abs(c1-u1a), dim=0, keepdim=True)*28.0,0,1)
                same2 = 1.0 - torch.clamp(torch.mean(torch.abs(c2-u2a), dim=0, keepdim=True)*28.0,0,1)
                samem1= 1.0 - torch.clamp(torch.mean(torch.abs(cm1-um1a), dim=0, keepdim=True)*28.0,0,1)
                same = (same0*same1*same2*samem1).clamp(0,1)

                b01 = torch.clamp(torch.mean(torch.abs(c0-c1), dim=0, keepdim=True)*15.0,0,1)
                b12 = torch.clamp(torch.mean(torch.abs(c1-c2), dim=0, keepdim=True)*15.0,0,1)
                bm10= torch.clamp(torch.mean(torch.abs(cm1-c0), dim=0, keepdim=True)*15.0,0,1)
                boundary = (b01*b12*bm10).clamp(0,1)
                mean_jump = (b01 + b12 + bm10) / 3.0
                # mosaic on sphere: uniform inside cell, clear jumps across cell borders, periodic along kinh/vĩ
                s_kv = same * boundary * (mean_jump > 0.15).float() * (same > 0.34).float() * v
                kin_vi_scores.append(s_kv)

            s = torch.sqrt(torch.clamp(kin_vi_scores[0]*kin_vi_scores[1], 0, 1)) * valid_t
            score = torch.maximum(score, s)

        out_t = score.clamp(0,1)
        out_up = torch.nn.functional.interpolate(out_t.unsqueeze(0), size=(eh,ew), mode='bilinear', align_corners=False)[0,0]
        valid_full = torch.as_tensor(ad.in_domain(ad.directions(eh, ew)).astype(np.float32), device=dev)
        out_up = (out_up * valid_full).clamp(0,1)
        out_eyes.append(out_up.detach().cpu().numpy().astype(np.float32))

    if len(out_eyes) == 1:
        return out_eyes[0]
    return np.concatenate(out_eyes, axis=1)


def _merge_nearby_boxes(boxes: list[tuple[int,int,int,int]], gap: int = 24) -> list[tuple[int,int,int,int]]:
    """Merge boxes that overlap or are within gap pixels; keeps variable sizes."""
    merged = []
    for b in boxes:
        x0,y0,x1,y1 = b
        changed = True
        while changed:
            changed = False
            keep = []
            for mbox in merged:
                mx0,my0,mx1,my1 = mbox
                near = not (x1 + gap <= mx0 or mx1 + gap <= x0 or y1 + gap <= my0 or my1 + gap <= y0)
                if near:
                    x0,y0,x1,y1 = min(x0,mx0),min(y0,my0),max(x1,mx1),max(y1,my1)
                    changed = True
                else:
                    keep.append(mbox)
            merged = keep
        merged.append((x0,y0,x1,y1))
    return merged


def _process_chunk_eyes(
    frames_u8: np.ndarray,
    adapter: Any,
    model: UnifiedChunkModel,
    cfg: InferConfig,
    device: str,
    use_amp: bool,
    patch_size: int,
    want_preview: bool,
    prev_eye_masks: list[Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any] | None, dict[str, Any], list[Any]]:
    import torch
    import torch.nn.functional as F
    from .metrics import seam_error  # local import avoids cycles

    t_count, full_h, full_w, _ = frames_u8.shape
    frames = frames_u8.astype(np.float32) / 255.0
    eyes = adapter.split_eyes(frames)
    out_eyes: list[np.ndarray] = []
    preview: dict[str, Any] | None = None
    stats: dict[str, Any] = {"regions": 0, "patches": 0, "mask_pixels": 0, "roi_mode": "roi_cluster"}
    next_prev_masks: list[Any] = []

    for eye in eyes:
        h, w = eye.shape[1], eye.shape[2]
        dirs_full = adapter.directions(h, w)
        valid_np = adapter.in_domain(dirs_full)
        orig_eye = eye.copy()

        # 1) Mask pass on downscaled frame (cheap) to find ROI regions.
        detect_max_w = min(w, 768)
        if w > detect_max_w:
            scale = detect_max_w / float(w)
            dw, dh = max(64, int(w * scale) // 8 * 8), max(64, int(h * scale) // 8 * 8)
        else:
            dw, dh = w, h
        eye_small = eye
        if (dw, dh) != (w, h):
            # spherical downsample by sampling sphere directions at target resolution
            dirs_small = adapter.directions(dh, dw)
            eye_small_list = []
            for i in range(t_count):
                timg = torch.from_numpy(np.ascontiguousarray(eye[i].transpose(2,0,1))).unsqueeze(0)
                samp, _ = sample_erp_torch(timg, dirs_small, adapter, padding_mode="border")
                eye_small_list.append(samp[0].detach().cpu().numpy().transpose(1,2,0))
            eye_small = np.stack(eye_small_list, axis=0)
        x_small = torch.from_numpy(np.ascontiguousarray(eye_small.transpose(0, 3, 1, 2))).to(device)
        v_small = torch.as_tensor(adapter.in_domain(adapter.directions(dh, dw)), dtype=torch.float32, device=device).view(1,1,1,dh,dw)
        with torch.no_grad():
            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp and device == "cuda")
            with ctx:
                out_s = model(x_small.unsqueeze(0), v_small, return_aux=False)
            mask_small = torch.sigmoid(out_s["mask_logits"][0].float())[:, 0]  # [T,dh,dw]
            del out_s
        mask_full = F.interpolate(mask_small.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)[:,0]
        # temporal smoothing/carry-over
        if prev_eye_masks is not None and len(prev_eye_masks) > len(next_prev_masks):
            prev = prev_eye_masks[len(next_prev_masks)]
            if prev is not None and prev.shape == mask_full.shape[-2:]:
                mask_full = mask_full.clone()
                mask_full[0] = torch.maximum(mask_full[0], prev.to(mask_full.device) * 0.35)
        if mask_full.shape[0] > 1:
            smoothed = mask_full.clone()
            for ti in range(1, mask_full.shape[0]):
                smoothed[ti] = torch.maximum(mask_full[ti], smoothed[ti - 1] * 0.25)
            for ti in range(mask_full.shape[0] - 2, -1, -1):
                smoothed[ti] = torch.maximum(smoothed[ti], smoothed[ti + 1] * 0.25)
            mask_full = smoothed
        next_prev_masks.append(mask_full[-1].detach().clone())

        # Heuristic mask fallback/assist (blocky mosaic detector) - spherical tangent patches.
        model_mask_np = mask_full.detach().cpu().numpy().astype(np.float32)
        heur_np = None
        if cfg.mask_mode in ("auto", "heuristic"):
            heur_np = np.stack([_heuristic_mosaic_mask(orig_eye[ti], adapter=adapter) for ti in range(t_count)], axis=0)
            heur_np = heur_np * valid_np.astype(np.float32)[None, ...]
        if cfg.mask_mode == "heuristic" and heur_np is not None:
            comb = heur_np
        elif cfg.mask_mode == "model":
            comb = model_mask_np
        elif cfg.mask_mode == "auto" and heur_np is not None:
            # Hybrid: support each other, not blind follow.
            agree = np.minimum(model_mask_np, heur_np)
            only_model = np.clip(model_mask_np - heur_np, 0, 1)
            only_heur = np.clip(heur_np - model_mask_np, 0, 1)
            comb = np.clip(agree + 0.5 * only_heur + 0.35 * only_model, 0, 1)
        else:
            comb = model_mask_np

        max_regions = max(1, int(cfg.max_regions or 100))
        min_regions = max(1, int(getattr(cfg, 'min_regions', 1) or 1))
        fixed_thr = bool(getattr(cfg, 'mask_threshold_fixed', False))
        score_for_thr = np.max(comb, axis=0) * valid_np.astype(np.float32)
        thr_used = _select_threshold_for_regions(
            score_for_thr, valid_np, adapter,
            min_regions=min_regions, max_regions=max_regions,
            default_thr=float(cfg.mask_threshold), fixed=fixed_thr,
            min_pixels=int(cfg.min_region_pixels),
        )
        mask_union = (score_for_thr >= thr_used) & valid_np

        frame_region_counts = []
        for ti in range(comb.shape[0]):
            m_np = ((comb[ti] * valid_np.astype(np.float32)) >= thr_used).astype(np.uint8)
            regs = extract_regions_spherical(m_np, dirs_full, adapter, min_pixels=cfg.min_region_pixels, margin_deg=cfg.margin_deg, max_regions=max_regions)
            frame_region_counts.append(len(regs))
        eye_idx = len(next_prev_masks) - 1
        stats.setdefault("frame_region_counts", []).extend(frame_region_counts)
        stats.setdefault("eye_region_counts", []).append({"eye": eye_idx, "per_frame": frame_region_counts})

        regs = extract_regions_spherical((mask_union>0).astype(np.uint8), dirs_full, adapter, min_pixels=cfg.min_region_pixels, margin_deg=cfg.margin_deg, max_regions=max_regions)
        eye_idx = len(next_prev_masks) - 1
        stats.setdefault("eye_region_counts", []).append({"eye": eye_idx, "per_frame": frame_region_counts})
        print(f"[infer] eye={eye_idx} mosaic_regions/frame={frame_region_counts} spherical_regions={len(regs)}", flush=True)
        stats["mask_pixels"] += int(mask_union.sum())
        stats["regions"] += int(max(frame_region_counts) if frame_region_counts else 0)
        out_eye = orig_eye.copy()
        if want_preview:
            preview = {
                "input": (np.clip(orig_eye[-1],0,1)*255).astype(np.uint8),
                "restored_full": (np.clip(out_eye[-1],0,1)*255).astype(np.uint8),
                "mask_full": (np.clip(mask_full[-1].detach().cpu().numpy(),0,1)*255).astype(np.uint8),
                "mask": (np.clip(mask_full[-1].detach().cpu().numpy(),0,1)*255).astype(np.uint8),
                "orig_frame": (np.clip(orig_eye[-1],0,1)*255).astype(np.uint8),
                "frame": (np.clip(out_eye[-1],0,1)*255).astype(np.uint8),
            }

        # Restore on spherical tangent patches (no 2D equirect crop processing)
        for reg in regs:
            patch_size = max(64, int(cfg.tile_size) or 128)
            patch_size = ((patch_size + 7)//8)*8
            dirs_patch = tangent_patch_directions(reg.center, reg.rx*1.35, reg.ry*1.35, patch_size, reg.rotation)
            grid_np, valid_patch = adapter.normalized_coords(dirs_patch)
            grid = torch.as_tensor(grid_np.astype(np.float32), device=device).unsqueeze(0).contiguous()
            valid_t = torch.as_tensor(valid_patch.astype(np.float32), device=device).view(1,1,patch_size,patch_size)

            patches = []
            for ti in range(t_count):
                src = torch.from_numpy(np.ascontiguousarray(orig_eye[ti:ti+1].transpose(0,3,1,2))).to(device)
                with torch.no_grad():
                    p = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
                patches.append(p)
            patch_seq = torch.cat(patches, dim=0).unsqueeze(0)  # [1,T,3,P,P]

            # sample mask on spherical patch
            m_patches = []
            for ti in range(t_count):
                m_eq = mask_full[ti:ti+1].unsqueeze(1).to(device)
                with torch.no_grad():
                    mp = F.grid_sample(m_eq, grid, mode="bilinear", padding_mode="border", align_corners=False)
                m_patches.append(mp)
            mask_seq = torch.cat(m_patches, dim=0).unsqueeze(0)  # [1,T,1,P,P]

            focus = (mask_seq > max(0.1, cfg.mask_threshold*0.5)).float()
            k = max(3, min(31, (patch_size//20)*2+1))
            kernel = torch.ones(1,1,k,k, device=device, dtype=focus.dtype)
            focus_ctx = torch.clamp(F.conv2d(focus.reshape(-1,1,patch_size,patch_size), kernel, padding=k//2), 0, 1).reshape(1,t_count,1,patch_size,patch_size)
            patch_in = patch_seq * focus_ctx
            v_seq = valid_t.view(1,1,1,patch_size,patch_size)

            with torch.no_grad():
                ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp and device == "cuda")
                with ctx:
                    out_r = model(patch_in, v_seq, return_aux=False)
                restored_seq = out_r["restored"][0].float().clamp(0,1)
                mask_out = torch.sigmoid(out_r["mask_logits"][0].float())[:, :1]
                del out_r

            comp_mask = torch.clamp(torch.maximum(mask_seq[0], mask_out) * focus_ctx[0] * valid_t, 0, 1)
            # project back to equirect by spherical sample coordinates
            xs = ((grid_np[...,0] + 1) * 0.5 * (w-1)).reshape(-1)
            ys = ((grid_np[...,1] + 1) * 0.5 * (h-1)).reshape(-1)
            ok = valid_patch.reshape(-1)
            xi = np.clip(np.round(xs[ok]).astype(np.int32),0,w-1)
            yi = np.clip(np.round(ys[ok]).astype(np.int32),0,h-1)
            for ti in range(t_count):
                src_patch = restored_seq[ti].detach().cpu().numpy().transpose(1,2,0).reshape(-1,3)[ok]
                alpha = comp_mask[ti,0].detach().cpu().numpy().reshape(-1)[ok][:,None]
                orig = out_eye[ti, yi, xi, :]
                out_eye[ti, yi, xi, :] = (src_patch * alpha + orig * (1-alpha)).astype(np.float32)
            stats["patches"] += 1
            del patch_seq, mask_seq, restored_seq, mask_out, comp_mask

        if want_preview:
            preview = {
                "input": (np.clip(orig_eye[-1],0,1)*255).astype(np.uint8),
                "restored_full": (np.clip(out_eye[-1],0,1)*255).astype(np.uint8),
                "mask_full": (np.clip(mask_full[-1].detach().cpu().numpy(),0,1)*255).astype(np.uint8),
                "mask": (np.clip(mask_full[-1].detach().cpu().numpy(),0,1)*255).astype(np.uint8),
                "orig_frame": (np.clip(orig_eye[-1],0,1)*255).astype(np.uint8),
                "frame": (np.clip(out_eye[-1],0,1)*255).astype(np.uint8),
            }
        out_eyes.append(out_eye)
    combined = adapter.combine_eyes(out_eyes)
    out_u8 = np.clip(combined * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out_u8, preview, stats, next_prev_masks


def run_inference(
    input_path: str | Path,
    output_path: str | Path | None,
    config: dict[str, Any] | InferConfig | None = None,
    *,
    dry_run: bool = False,
    strict_format: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """Run streaming spherical mosaic restoration on a video."""
    import torch

    cfg = config if isinstance(config, InferConfig) else InferConfig.from_dict(config or {})
    adapter = get_adapter(cfg.format)
    source = Path(input_path)
    info = probe_video(source, adapter, strict_format=strict_format)

    width = int(cfg.width or info["width"])
    height = int(cfg.height or info["height"])
    if width <= 0 or height <= 0:
        raise VideoFormatError(f"invalid target resolution {width}x{height}")
    if adapter.eye_count == 2 and width % 2 != 0:
        width += 1
    fps = float(cfg.fps or info["fps"] or 30.0)
    adapter.validate_frame_shape((height, width, 3))

    device = select_device(cfg.device)
    if device == "cpu" and (cfg.device or "auto").lower() != "cpu":
        # still allow CPU, but make the fallback explicit in the result
        device_note = "ROCm GPU unavailable; using CPU fallback"
    else:
        device_note = "native device"
    precision, use_amp = _resolve_precision(cfg.precision, device)

    if not cfg.checkpoint:
        raise ValueError("infer requires --checkpoint (or config infer.checkpoint)")
    model, ckpt_meta = load_checkpoint_model(cfg.checkpoint, device, fallback_cfg=None)
    model.eval()

    total_frames = info.get("total_frames") or (int(round(info["duration"] * fps)) if info.get("duration") else None)
    plan: dict[str, Any] = {
        "input": str(source),
        "output": str(output_path) if output_path else None,
        "dry_run": bool(dry_run),
        "source": info,
        "target": {"width": width, "height": height, "fps": fps},
        "adapter": adapter.to_public_dict(),
        "device": device,
        "device_note": device_note,
        "precision": precision,
        "chunk_size": int(max(1, cfg.chunk_size)),
        "tile_size": int(max(8, cfg.tile_size)),
        "mask_threshold": cfg.mask_threshold,
        "checkpoint": str(cfg.checkpoint),
        "checkpoint_epoch": ckpt_meta.get("epoch") if isinstance(ckpt_meta, dict) else None,
        "audio": info.get("audio"),
        "metadata_tags": info.get("tags"),
        "estimated_chunks": None if not total_frames else int(math.ceil(total_frames / max(1, cfg.chunk_size))),
        "codec": cfg.codec,
    }
    if dry_run:
        if progress_cb:
            progress_cb({"stage": "dry-run", "done": 0, "total": total_frames or 0, "fps": 0.0, "eta": 0.0, "plan": plan})
        return plan

    if output_path is None:
        raise ValueError("output_path is required unless --dry-run is set")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.resolve() == source.resolve():
        raise ValueError("output path must differ from input path")

    enc_cmd = _encoder_cmd(output, source, width, height, fps, cfg.codec, cfg.preset, cfg.crf, info)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=width * height * 3 * 2)
    started = time.time()
    frames_done = 0
    chunks_done = 0
    preview_last: dict[str, Any] | None = None
    stats_last: dict[str, Any] = {}
    oom_reductions: list[str] = []
    prev_eye_masks: list[Any] | None = None
    try:
        with FFmpegChunkReader(source, width, height, info["width"], info["height"]) as reader:
            for chunk in reader.chunks(max(1, cfg.chunk_size)):
                # OOM-safe recursive processing: split temporal chunk, then reduce patch size.
                chunk_size = max(1, cfg.chunk_size)
                patch_size = int(max(8, cfg.tile_size))
                pending = [(chunk, patch_size)]
                outs: list[np.ndarray] = []
                while pending:
                    cur, ps = pending.pop(0)
                    try:
                        out_u8, pv, st, next_prev = _process_chunk_eyes(
                            cur, adapter, model, cfg, device, use_amp, ps,
                            want_preview=progress_cb is not None or bool(cfg.save_preview),
                            prev_eye_masks=prev_eye_masks,
                        )
                        outs.append(out_u8)
                        stats_last = st
                        prev_eye_masks = next_prev
                        if pv is not None:
                            preview_last = pv
                        if ps != int(max(8, cfg.tile_size)):
                            oom_reductions.append(f"tile_size->{ps}")
                    except Exception as exc:
                        if not is_oom(exc):
                            raise
                        empty_cache()
                        if len(cur) > 1:
                            mid = len(cur) // 2
                            oom_reductions.append(f"chunk {len(cur)}->{mid}+{len(cur) - mid}")
                            pending = [(cur[:mid], ps), (cur[mid:], ps)] + pending
                        elif ps > 16:
                            new_ps = max(8, ps // 2)
                            oom_reductions.append(f"tile_size {ps}->{new_ps}")
                            pending = [(cur, new_ps)] + pending
                        else:
                            raise RuntimeError(
                                "GPU out of memory even at chunk=1, tile=8. Close other GPU apps or use a smaller resolution."
                            ) from exc
                for out_u8 in outs:
                    if enc.stdin is None:
                        raise RuntimeError("encoder stdin closed unexpectedly")
                    try:
                        enc.stdin.write(out_u8.tobytes())
                    except (BrokenPipeError, OSError) as exc:
                        enc_err = b""
                        try:
                            if enc.stderr:
                                enc_err = enc.stderr.read()
                        except Exception:
                            pass
                        raise RuntimeError(
                            f"ffmpeg encode failed early (exit {enc.poll()}): "
                            f"{(enc_err or b'').decode('utf-8', 'replace').strip()[:600]}"
                        ) from exc
                    frames_done += out_u8.shape[0]
                chunks_done += 1
                elapsed = max(1e-6, time.time() - started)
                rate = frames_done / elapsed
                eta = (max(0, total_frames - frames_done) / rate) if (total_frames and rate > 0) else 0.0
                if progress_cb:
                    ev = {
                            "stage": "infer",
                            "done": frames_done,
                            "total": total_frames or 0,
                            "fps": rate,
                            "eta": eta,
                            "elapsed": elapsed,
                            "chunks": chunks_done,
                            "preview": preview_last,
                            "stats": stats_last,
                            "oom_reductions": oom_reductions,
                        }
                    fr = (stats_last or {}).get("frame_region_counts") or []
                    eyes = (stats_last or {}).get("eye_region_counts") or []
                    if fr:
                        tail = fr[-min(len(fr), 16):]
                        ev["frame_region_counts"] = tail
                        msg = f"regions/frame(last)={tail[-1]} max={max(fr)} counts={tail}"
                        if eyes:
                            parts = []
                            for e in eyes:
                                pf = e.get('per_frame') or []
                                parts.append(f"eye{e.get('eye')}:{pf[-8:]}")
                            msg += " per_eye=" + " | ".join(parts)
                        ev["message"] = msg
                    progress_cb(ev)
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("inference cancelled by user")
    except BaseException:
        try:
            if enc.stdin:
                enc.stdin.close()
        except Exception:
            pass
        enc.kill()
        try:
            enc.wait(timeout=10)
        except Exception:
            pass
        empty_cache()
        raise
    finally:
        if enc.stdin is not None:
            try:
                enc.stdin.close()
            except Exception:
                pass
    try:
        enc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        enc.kill()
        enc.wait(timeout=10)
    enc_err = enc.stderr.read() if enc.stderr is not None else b""
    if enc.returncode != 0:
        msg = (enc_err or b"").decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg encode failed (exit {enc.returncode}): {msg[:600]}")
    elapsed = time.time() - started
    if preview_last and cfg.save_preview:
        save_preview_images(preview_last, cfg.save_preview)

    result = dict(plan)
    result.update(
        {
            "frames_written": frames_done,
            "chunks": chunks_done,
            "elapsed": elapsed,
            "fps_processed": frames_done / max(elapsed, 1e-6),
            "oom_reductions": oom_reductions,
            "stats": stats_last,
            "output": str(output),
        }
    )
    if progress_cb:
        progress_cb(
            {
                "stage": "done",
                "done": frames_done,
                "total": total_frames or frames_done,
                "fps": result["fps_processed"],
                "eta": 0.0,
                "elapsed": elapsed,
                "chunks": chunks_done,
                "preview": preview_last,
                "stats": stats_last,
                "oom_reductions": oom_reductions,
            }
        )
    return result


def save_preview_images(preview: dict[str, Any], out_prefix: str | Path) -> list[str]:
    """Save 4-panel preview PNG(s): Mask | Spherical Patch | Restored | Seam Diff."""
    from PIL import Image

    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def _to_rgb(arr: np.ndarray) -> Image.Image:
        arr = np.asarray(arr)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")

    if "mask" in preview and "spherical_patch" in preview:
        def _sph_resize(im, size=256):
            from core.dataset import _spherical_resize_rgb
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            return Image.fromarray(_spherical_resize_rgb(arr, size, size))
        mask = _sph_resize(_to_rgb(preview["mask"]))
        patch_img = _sph_resize(_to_rgb(preview["spherical_patch"]))
        restored = _sph_resize(_to_rgb(preview.get("restored_full", preview.get("restored"))))
        seam = _sph_resize(_to_rgb(preview.get("seam_diff", preview.get("restored"))))
        canvas = Image.new("RGB", (256 * 4, 256), (0, 0, 0))
        for i, im in enumerate((mask, patch_img, restored, seam)):
            canvas.paste(im, (i * 256, 0))
        p = prefix.with_name(prefix.name + "_panels.png")
        canvas.save(p)
        saved.append(str(p))
        # Also save the raw tangent patch and full-frame restored/mask for tests.
        p2 = prefix.with_name(prefix.name + "_patch.png")
        _to_rgb(preview["spherical_patch"]).save(p2)
        saved.append(str(p2))
        p3 = prefix.with_name(prefix.name + "_mask.png")
        _to_rgb(preview["mask"]).save(p3)
        saved.append(str(p3))
        p4 = prefix.with_name(prefix.name + "_seam_diff.png")
        _to_rgb(preview.get("seam_diff", restored)).save(p4)
        saved.append(str(p4))
    return saved


def bench_model(
    width: int = 512,
    height: int = 256,
    chunk_size: int = 4,
    precision: str = "auto",
    checkpoint: str | None = None,
    model_dict: dict[str, Any] | None = None,
    warmup: int = 2,
    iters: int = 5,
) -> dict[str, Any]:
    """Benchmark a chunk forward/backward pass on the selected device."""
    import torch

    device = select_device("auto")
    adapter = default_adapter()
    adapter.validate_frame_shape((height, width, 3))
    eye_h, eye_w = adapter.validate_frame_shape((height, width, 3))
    if checkpoint:
        model, _ = load_checkpoint_model(checkpoint, device)
    else:
        model = UnifiedChunkModel(ModelConfig.from_dict(model_dict or {})).to(device)
    model.train()
    resolved, use_amp = _resolve_precision(precision, device)
    x = torch.rand(1, chunk_size, 3, eye_h, eye_w, device=device) * 0.5
    target = torch.rand(1, chunk_size, 3, eye_h, eye_w, device=device) * 0.5
    mask = (torch.rand(1, chunk_size, 1, eye_h, eye_w, device=device) > 0.7).float()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    from .losses import TotalLoss
    loss_fn = TotalLoss()
    times: list[float] = []
    oom = False
    for i in range(warmup + iters):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp and device == "cuda"):
                out = model(x)
                losses = loss_fn(out["restored"], target, out["mask_logits"], mask)
            losses["total"].backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        except Exception as exc:
            if is_oom(exc):
                oom = True
                empty_cache()
                break
            raise
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
    else:
        free, total = 0, 0
    result = {
        "device": device,
        "precision": resolved,
        "width": width,
        "height": height,
        "chunk_size": chunk_size,
        "parameters": model.parameter_count(),
        "oom": oom,
        "step_ms": (sum(times) / len(times) * 1000.0) if times else None,
        "fps": (chunk_size / (sum(times) / len(times))) if times else None,
        "vram_free_gb": round(free / 1e9, 2) if device == "cuda" else None,
        "vram_total_gb": round(total / 1e9, 2) if device == "cuda" else None,
        "note": "OOM occurred; reduce chunk/tile/resolution" if oom else "ok",
    }
    del model
    empty_cache()
    return result
