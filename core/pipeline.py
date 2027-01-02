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
import sys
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
from .env import empty_cache, is_oom, is_rocm_runtime_error, select_device
from .model import ModelConfig, UnifiedChunkModel
from .spherical import (
    SphericalRegion,
    angles_from_dirs,
    angular_distance,
    dirs_to_tangent,
    extract_tangent_patch_torch,
    normalize,
    sample_erp_torch,
    seam_weight_map,
    smoothstep,
    tangent_frame,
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
    tile_size: int = 64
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
    min_regions: int = 0
    max_regions: int = 20
    mask_threshold_fixed: bool = False
    expected_regions_per_eye: int = 0  # 0=auto
    mask_mode: str = "auto"  # auto|model|heuristic
    save_preview: str | None = None
    export_masks: bool = False
    export_masks_dir: str | None = None
    export_masks_stride: int = 1
    detect_max_width: int = 0  # 0=auto (gfx1103 default 512)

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

def extract_regions_spherical(
    coverage: np.ndarray,
    dirs: np.ndarray,
    adapter: Any,
    *,
    min_pixels: int = 16,
    margin_deg: float = 1.5,
    max_regions: int = 20,
) -> list[SphericalRegion]:
    """Convert a spherical mask carrier into angular ellipse descriptors on S^2.

    No 2D ERP connected-component or bounding-box decision is used. Masked points
    are grouped by geodesic single-linkage on the sphere, filtered by solid angle
    (cos(lat)*dlon*dlat), then described by weighted spherical centre + tangent
    principal axes. Angular margin is added on S^2.
    """
    valid = adapter.in_domain(dirs)
    m = np.asarray(coverage, dtype=bool) & valid
    if not m.any():
        return []
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return []
    h, w = m.shape
    dlon = adapter.lon_span / max(float(w), 1.0)
    dlat = adapter.lat_span / max(float(h), 1.0)
    pixel_area_ref = dlon * dlat
    min_area = max(0.0, float(min_pixels)) * pixel_area_ref
    margin = math.radians(max(0.0, margin_deg))

    pts = np.asarray(dirs[ys, xs], dtype=np.float64)
    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
    lat = np.arcsin(np.clip(pts[:, 1], -1.0, 1.0))
    solid = np.maximum(np.cos(lat), 1e-4) * pixel_area_ref

    # Geodesic single-linkage with radius based on local carrier spacing.
    lat_step = max(math.radians(0.15), dlat * 1.2)
    max_pts = 3500
    if len(pts) > max_pts:
        sel = np.linspace(0, len(pts) - 1, max_pts, dtype=np.int64)
    else:
        sel = np.arange(len(pts), dtype=np.int64)
    pts_s = pts[sel]
    parent = list(range(len(sel)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def uni(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    step = 512
    for i0 in range(0, len(sel), step):
        i1 = min(len(sel), i0 + step)
        p1 = pts_s[i0:i1]
        for j0 in range(i0, len(sel), step):
            j1 = min(len(sel), j0 + step)
            p2 = pts_s[j0:j1]
            dots = np.clip(p1 @ p2.T, -1.0, 1.0)
            ang = np.arccos(dots)
            lat1 = np.arcsin(np.clip(p1[:, 1], -1.0, 1.0))[:, None]
            lat2 = np.arcsin(np.clip(p2[:, 1], -1.0, 1.0))[None, :]
            thr = np.maximum(dlat, np.maximum(dlon * np.maximum(np.cos(lat1), 1e-3), dlon * np.maximum(np.cos(lat2), 1e-3))) * 2.5
            thr = np.maximum(thr, lat_step)
            pairs = np.where(ang <= thr)
            for ii, jj in zip(pairs[0].tolist(), pairs[1].tolist()):
                uni(i0 + ii, j0 + jj)
    roots_s = np.array([find(i) for i in range(len(sel))], dtype=np.int64)
    if len(pts) == len(sel):
        roots = roots_s
    else:
        roots = np.empty(len(pts), dtype=np.int64)
        for i0 in range(0, len(pts), 1024):
            i1 = min(len(pts), i0 + 1024)
            dots = np.clip(pts[i0:i1] @ pts_s.T, -1.0, 1.0)
            nn = np.argmax(dots, axis=1)
            roots[i0:i1] = roots_s[nn]

    comp_map: dict[int, list[int]] = {}
    for i, r in enumerate(roots.tolist()):
        comp_map.setdefault(int(r), []).append(i)

    regions: list[tuple[float, SphericalRegion]] = []
    for idxs in comp_map.values():
        ii = np.asarray(idxs, dtype=np.int64)
        comp_solid = solid[ii]
        area = float(comp_solid.sum())
        if area <= 0.0 or area < max(min_area, 1e-12):
            continue
        pix_dirs = pts[ii]
        center = normalize((pix_dirs * comp_solid[:, None]).sum(axis=0))
        a, b, front = dirs_to_tangent(pix_dirs, center)
        keep = front
        if not np.any(keep):
            continue
        a, b, sw = a[keep], b[keep], comp_solid[keep]
        area = float(sw.sum())
        if area <= 1e-12:
            continue
        ma = float((sw * a).sum() / area)
        mb = float((sw * b).sum() / area)
        da, db = a - ma, b - mb
        caa = float((sw * da * da).sum() / area)
        cbb = float((sw * db * db).sum() / area)
        cab = float((sw * da * db).sum() / area)
        theta = 0.5 * math.atan2(2.0 * cab, caa - cbb)
        ct, st = math.cos(theta), math.sin(theta)
        p1 = da * ct + db * st
        p2 = -da * st + db * ct
        rx = float(np.percentile(np.abs(p1), 99.0)) + margin
        ry = float(np.percentile(np.abs(p2), 99.0)) + margin
        max_ax = max(rx, ry)
        min_ax = max(math.radians(0.5), 0.35 * max_ax)
        rx = min(math.radians(85.0), max(rx, min_ax))
        ry = min(math.radians(85.0), max(ry, min_ax))
        regions.append((area, SphericalRegion(center=center, rx=rx, ry=ry, rotation=theta, kind="ellipse")))
    regions.sort(key=lambda item: item[0], reverse=True)
    return [r for _, r in regions[:max_regions]]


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


def _normalize_patch_size(value: Any, default: int = 64) -> int:
    """Shared train/infer tangent patch geometry: positive, multiple of 8."""
    try:
        v = int(value or default)
    except (TypeError, ValueError):
        v = default
    v = max(8, v)
    return ((v + 7) // 8) * 8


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
    patch_size = _normalize_patch_size(cfg.tile_size, default=64)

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


def _configure_runtime_for_device(device: str) -> None:
    """Apply conservative runtime knobs for ROCm stability."""
    if device != "cuda":
        return
    # Keep MIOpen from exhaustive/unstable searches on gfx1103.
    os.environ.setdefault("MIOPEN_LOG_LEVEL", "3")
    os.environ.setdefault("MIOPEN_FIND_MODE", "2")
    os.environ.setdefault("MIOPEN_CONV_PRECISE_ROCM_TUNING", "0")
    try:
        import torch
        # Avoid nondeterministic/unsupported algo choices where possible.
        if torch.cuda.is_available():
            torch.backends.cudnn.enabled = True  # maps to MIOpen on HIP build
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = False
    except Exception:
        pass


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
    # Always include source as input 1 for metadata/chapters mapping.
    cmd += ["-i", str(source), "-map", "0:v:0"]
    if has_audio:
        cmd += ["-map", "1:a:0?"]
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
    """Legacy compatibility shim.

    Returns coarse ERP carrier boxes for spherical regions; no ERP connected
    component or box-growing decision is used. Prefer S^2 region APIs directly.
    """
    h, w = mask.shape
    if dirs is None or adapter is None:
        return []
    regs = extract_regions_spherical((mask > 0).astype(np.uint8), dirs, adapter,
                                     min_pixels=16, margin_deg=0.0, max_regions=max_boxes)
    boxes: list[tuple[int, int, int, int]] = []
    for r in regs:
        sd = r.signed_distance(dirs)
        inside = (sd >= -math.radians(0.5)) & adapter.in_domain(dirs)
        ys_idx, xs_idx = np.where(inside)
        if len(xs_idx) == 0:
            continue
        x0, x1 = int(xs_idx.min()), int(xs_idx.max()) + 1
        y0, y1 = int(ys_idx.min()), int(ys_idx.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        mx = max(margin_min, int(bw * margin_ratio))
        my = max(margin_min, int(bh * margin_ratio))
        x0 = max(0, x0 - mx); x1 = min(w, x1 + mx)
        y0 = max(0, y0 - my); y1 = min(h, y1 + my)
        x1 = min(w, max(x0 + 8, _pad8(x1 - x0, w - x0) + x0))
        y1 = min(h, max(y0 + 8, _pad8(y1 - y0, h - y0) + y0))
        boxes.append((x0, y0, x1, y1))
    return boxes[:max_boxes]


def _count_mask_regions(mask_bin: np.ndarray, adapter: Any, min_pixels: int = 16, max_regions: int = 100) -> int:
    # spherical region count on mask grid (area-filtered via extract_regions_spherical)
    m = np.asarray(mask_bin > 0)
    if not m.any():
        return 0
    dirs = adapter.directions(m.shape[0], m.shape[1])
    regs = extract_regions_spherical(m.astype(np.float32), dirs, adapter, min_pixels=max(1, int(min_pixels)), margin_deg=0.0, max_regions=max_regions)
    return len(regs)


def _pool_score_max(score: np.ndarray, valid: np.ndarray | None, max_side: int = 112) -> tuple[np.ndarray, np.ndarray, int]:
    """Area-preserving max-pool of a score carrier for fast threshold search."""
    import torch
    import torch.nn.functional as F

    h, w = score.shape
    ds = max(1, int(math.ceil(max(h, w) / float(max_side))))
    h2 = max(1, int(math.ceil(h / ds)))
    w2 = max(1, int(math.ceil(w / ds)))
    t = torch.from_numpy(np.ascontiguousarray(score, dtype=np.float32))[None, None]
    pooled = F.adaptive_max_pool2d(t, (h2, w2))[0, 0].numpy()
    if valid is not None:
        v = torch.from_numpy(np.ascontiguousarray(valid, dtype=np.float32))[None, None]
        pv = F.adaptive_max_pool2d(v, (h2, w2))[0, 0].numpy() > 0.5
    else:
        pv = np.ones((h2, w2), dtype=bool)
    return pooled.astype(np.float32), pv, ds


def _select_threshold_for_eye_scores(
    eye_scores: list[np.ndarray],
    eye_valids: list[np.ndarray] | None,
    adapter: Any,
    *,
    min_regions: int,
    max_regions: int,
    default_thr: float,
    fixed: bool,
    min_pixels: int = 16,
    max_eval_frames: int = 5,
) -> tuple[float, dict[str, Any]]:
    """Choose one mask threshold globally across all eyes.

    AUTO mode searches a dense threshold ladder and scores each candidate by:
      1. whether every eye's median region count is inside [MIN, MAX],
      2. distance of out-of-range counts from the range,
      3. L/R imbalance (for stereo),
      4. proximity of the average region count to the middle of [MIN, MAX],
      5. temporal variance of region counts,
      6. an area penalty (so a low threshold that merges regions into one huge
         blob is not preferred over compact regions) and a confidence penalty
         (mean score inside the mask),
      7. preferring the higher (more conservative) threshold on ties.
    If min_regions==0, the empty-mask case is allowed (no forced false positive).
    """
    if fixed:
        return float(default_thr), {
            "mode": "fixed",
            "thr": float(default_thr),
            "thresholds": [float(default_thr)],
            "min_regions": int(min_regions),
            "max_regions": int(max_regions),
            "reason": "fixed threshold",
        }
    lo = max(0, int(min_regions))
    hi = max(lo, int(max_regions))
    scores = []
    valids = []
    if eye_valids is None:
        eye_valids = [None] * len(eye_scores)
    for arr, val in zip(eye_scores, eye_valids):
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 2:
            a = a[None]
        scores.append(a)
        if val is None:
            valids.append([None] * a.shape[0])
        else:
            v = np.asarray(val, dtype=bool)
            valids.append([v] * a.shape[0])
    n_eyes = len(scores)
    eval_idx: list[list[int]] = []
    for a in scores:
        t = a.shape[0]
        if t <= max_eval_frames:
            eval_idx.append(list(range(t)))
        else:
            eval_idx.append(sorted({int(round(i * (t - 1) / (max_eval_frames - 1))) for i in range(max_eval_frames)}))
    # Pre-pool for speed; keep per-eye geometry for region extraction.
    pooled: list[list[tuple[np.ndarray, np.ndarray]]] = []
    pooled_dirs: list[np.ndarray] = []
    pooled_mp: list[int] = []
    for e in range(n_eyes):
        frames = []
        dirs_e = None
        mp_e = max(1, int(min_pixels))
        for ti in range(len(scores[e])):
            s, v, ds = _pool_score_max(scores[e][ti], valids[e][ti] if valids[e][ti] is not None else None, max_side=112)
            if dirs_e is None:
                dirs_e = adapter.directions(s.shape[0], s.shape[1])
                mp_e = max(1, int(round(min_pixels * (s.shape[0] * s.shape[1]) / max(1, scores[e].shape[1] * scores[e].shape[2]))))
            frames.append((s, v))
        pooled.append(frames)
        pooled_dirs.append(dirs_e if dirs_e is not None else adapter.directions(8, 8))
        pooled_mp.append(mp_e)

    candidates = sorted(set(
        [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50,
         0.42, 0.36, 0.31, 0.27, 0.235, 0.205, 0.18, 0.16, 0.14, 0.125,
         0.11, 0.095, 0.08, 0.065, 0.05, 0.04, 0.03, 0.02]
        + [float(default_thr)]
    ), reverse=True)
    center = 0.5 * (lo + hi)
    best_key = None
    best_thr = float(default_thr)
    best_info: dict[str, Any] = {}
    for thr in candidates:
        per_eye_med: list[float] = []
        per_eye_counts: list[list[int]] = []
        out_dist_total = 0.0
        out_frame_frac = 0.0
        area_terms: list[float] = []
        quality_terms: list[float] = []
        frame_total = 0
        for e in range(n_eyes):
            counts = []
            for ti in eval_idx[e]:
                s, v = pooled[e][ti]
                mask = (s >= thr) & v
                vsum = max(1, int(v.sum()))
                area_terms.append(float(mask.sum()) / float(vsum))
                if mask.any():
                    quality_terms.append(float(s[mask].mean()))
                    regs = extract_regions_spherical(mask.astype(np.float32), pooled_dirs[e], adapter, min_pixels=pooled_mp[e], margin_deg=0.0, max_regions=hi + 12)
                    c = len(regs)
                else:
                    quality_terms.append(0.0)
                    c = 0
                counts.append(int(c))
            per_eye_counts.append(counts)
            med = float(np.median(counts)) if counts else 0.0
            per_eye_med.append(med)
            if med < lo:
                out_dist_total += lo - med
            elif med > hi:
                out_dist_total += med - hi
            out_frame_frac += sum(1 for c in counts if c < lo or c > hi) / max(1, len(counts))
            frame_total += len(counts)
        out_eyes = sum(1 for c in per_eye_med if c < lo or c > hi)
        imbalance = abs(per_eye_med[0] - per_eye_med[-1]) if n_eyes > 1 else 0.0
        center_dist = abs((sum(per_eye_med) / max(1, n_eyes)) - center)
        temporal_var = float(np.mean([np.std(c) for c in per_eye_counts])) if per_eye_counts else 0.0
        mean_area = float(np.mean(area_terms)) if area_terms else 0.0
        max_area = float(np.max(area_terms)) if area_terms else 0.0
        area_pen = float(np.mean([max(0.0, a - 0.06) for a in area_terms])) if area_terms else 0.0
        if max_area > 0.5:
            area_pen += (max_area - 0.5)
        mean_quality = float(np.mean(quality_terms)) if quality_terms else 0.0
        quality_pen = 1.0 - mean_quality
        key = (
            1 if out_eyes else 0,
            round(out_dist_total, 3),
            round(imbalance, 3),
            round(center_dist, 3),
            round(out_frame_frac, 3),
            round(temporal_var, 3),
            round(area_pen, 4),
            round(quality_pen, 4),
            -float(thr),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_thr = float(thr)
            best_info = {
                "mode": "auto",
                "thr": float(thr),
                "thresholds": [float(thr)],
                "per_eye_median_counts": per_eye_med,
                "per_eye_frame_counts": per_eye_counts,
                "out_of_range_eyes": int(out_eyes),
                "imbalance": float(imbalance),
                "center_distance": float(center_dist),
                "out_frame_frac": float(out_frame_frac),
                "area_frac": float(mean_area),
                "area_penalty": float(area_pen),
                "quality": float(mean_quality),
                "reason": (
                    f"in_range_eyes={n_eyes - out_eyes}/{n_eyes} "
                    f"out_dist={out_dist_total:.3f} imbalance={imbalance:.2f} "
                    f"center_dist={center_dist:.2f} area={mean_area:.3f} "
                    f"quality={mean_quality:.3f}"
                ),
            }
    best_info["min_regions"] = int(min_regions)
    best_info["max_regions"] = int(max_regions)
    return float(best_thr), best_info


def _select_threshold_for_regions(
    score: np.ndarray,
    valid_np: np.ndarray,
    adapter: Any,
    *,
    min_regions: int,
    max_regions: int,
    default_thr: float,
    fixed: bool,
    min_pixels: int = 16,
) -> float:
    """Backwards-compatible wrapper: evaluates one eye (or one full-frame score)."""
    s = np.asarray(score, dtype=np.float32)
    if s.ndim == 2:
        thr, _ = _select_threshold_for_eye_scores(
            [s], [valid_np], adapter,
            min_regions=min_regions, max_regions=max_regions,
            default_thr=default_thr, fixed=fixed, min_pixels=min_pixels,
        )
        return float(thr)
    eye_w = s.shape[2] // max(1, adapter.eye_count)
    if adapter.eye_count == 2 and eye_w * 2 == s.shape[2]:
        eyes_s = [s[:, :, :eye_w], s[:, :, eye_w:]]
        eyes_v = [valid_np[:, :eye_w], valid_np[:, eye_w:]]
    else:
        eyes_s = [s]
        eyes_v = [valid_np]
    thr, _ = _select_threshold_for_eye_scores(
        eyes_s, eyes_v, adapter,
        min_regions=min_regions, max_regions=max_regions,
        default_thr=default_thr, fixed=fixed, min_pixels=min_pixels,
    )
    return float(thr)


def _track_state_get(track_state: Any, eye_idx: int) -> list[dict[str, Any]]:
    if track_state is None:
        return []
    if isinstance(track_state, dict):
        st = track_state.setdefault(eye_idx, [])
        return st if isinstance(st, list) else []
    return []


def _track_state_set(track_state: Any, eye_idx: int, tracks: list[dict[str, Any]]) -> None:
    if isinstance(track_state, dict):
        track_state[eye_idx] = tracks


def _s2_track_step(tracks: list[dict[str, Any]], frame_idx: int) -> list[dict[str, Any]]:
    from .spherical_track import s2_track_step as _step
    return _step(tracks, frame_idx)


def _s2_track_update(
    tracks: list[dict[str, Any]],
    detections: list[SphericalRegion],
    frame_idx: int,
    *,
    max_match_deg: float = 8.0,
    max_missed: int = 3,
) -> tuple[list[dict[str, Any]], list[SphericalRegion], np.ndarray]:
    """S^2 track update via exp/log-map + parallel transport (see core.spherical_track)."""
    from .spherical_track import s2_track_update as _update
    return _update(
        tracks,
        detections,
        frame_idx,
        max_match_deg=max_match_deg,
        max_missed_track=max_missed,
        max_missed_mask=0,
        min_hits_carry=2,
    )


def _detect_mosaic_s2_frame(
    frame_eye: np.ndarray,
    adapter: Any,
    h: int,
    w: int,
    cfg: InferConfig,
    device: str | Any = "cuda",
) -> tuple[list[SphericalRegion], np.ndarray]:
    """S^2-native detector for one eye frame. Returns (regions, binary_mask[h,w])."""
    import torch
    from .spherical_detector import detect_spherical_mosaic

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")
    regs, mask = detect_spherical_mosaic(frame_eye, adapter, cfg=cfg, device=dev)
    if mask.shape != (h, w):
        mask = np.asarray(mask, dtype=np.float32)
        if mask.shape != (h, w):
            tmp = np.zeros((h, w), dtype=np.float32)
            mh, mw = mask.shape[:2]
            tmp[:min(h, mh), :min(w, mw)] = mask[:min(h, mh), :min(w, mw)]
            mask = tmp
    return list(regs), np.asarray(mask, dtype=np.float32)


def _heuristic_eye_mask(eye: np.ndarray, adapter: Any, min_area: int = 64) -> np.ndarray:
    """S^2-native mosaic mask for ONE eye. Returns binary-like float mask [H,W] (or [T,H,W])."""
    arr = np.asarray(eye)
    if arr.ndim == 4:
        return np.stack([_heuristic_eye_mask(a, adapter, min_area=min_area) for a in arr], axis=0)
    if arr.ndim != 3:
        raise ValueError(f"_heuristic_eye_mask expects [H,W,3] or [T,H,W,3], got {arr.shape}")
    frame = arr.astype(np.float32)
    if float(frame.max()) > 1.5:
        frame = frame / 255.0
    h, w = frame.shape[:2]
    # Use spherical detector (S^2) and produce mask only by spherical signed distance.
    cfg = InferConfig(mask_mode='heuristic', min_region_pixels=int(min_area), min_regions=0, max_regions=20)
    dev = "cuda" if _is_gfx1103() or (__import__("torch").cuda.is_available()) else "cpu"
    _regs, mask = _detect_mosaic_s2_frame(frame, adapter, h, w, cfg, device=dev)
    return np.asarray(mask, dtype=np.float32)


def _heuristic_mosaic_mask(frame_rgb: np.ndarray, min_area: int = 64, adapter: Any = None) -> np.ndarray:
    """Spherical mosaic detector for a full frame (splits stereo eyes if needed)."""
    ad = adapter or default_adapter
    eyes = ad.split_eyes(np.asarray(frame_rgb, dtype=np.float32))
    masks = [_heuristic_eye_mask(eye, ad, min_area=min_area) for eye in eyes]
    if len(masks) == 1:
        return masks[0]
    return np.concatenate(masks, axis=1)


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
    track_state: Any = None,
    frame_offset: int = 0,
) -> tuple[np.ndarray, dict[str, Any] | None, dict[str, Any], list[Any]]:
    import torch
    import torch.nn.functional as F
    from .metrics import seam_error  # local import avoids cycles

    t_count, full_h, full_w, _ = frames_u8.shape
    frames = frames_u8.astype(np.float32) / 255.0
    eyes = adapter.split_eyes(frames)
    out_eyes: list[np.ndarray] = []
    preview: dict[str, Any] | None = None
    last_patch_np: np.ndarray | None = None
    last_patch_region: Any = None
    stats: dict[str, Any] = {"regions": 0, "patches": 0, "mask_pixels": 0, "roi_mode": "roi_cluster"}
    next_prev_masks: list[Any] = []
    export_masks_full: list[np.ndarray] = []  # per-frame full-SBS uint8 mask for optional export

    for eye_idx_eye, eye in enumerate(eyes):
        h, w = eye.shape[1], eye.shape[2]
        dirs_full = adapter.directions(h, w)
        valid_np = adapter.in_domain(dirs_full)
        orig_eye = eye.copy()

        # 1) Mask pass on downscaled frame (cheap) to find ROI regions.
        # Conservative downscale for mask model on shared-memory iGPU (gfx1103).
        # Keeps quality reasonable while avoiding MIOpen workspace/OOM/launch failures.
        # gfx1103: 384 default (stable on 5.7GB shared VRAM). Heuristic S2 is primary.
        detect_max_w_default = 384 if (device == "cuda" and _is_gfx1103()) else 768
        detect_max_w = min(w, int(getattr(cfg, "detect_max_width", 0) or detect_max_w_default))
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
        x_small = torch.from_numpy(np.ascontiguousarray(eye_small.transpose(0, 3, 1, 2)))
        v_small = torch.as_tensor(adapter.in_domain(adapter.directions(dh, dw)), dtype=torch.float32).view(1,1,1,dh,dw)

        def _run_mask_model(x_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
            # Run mask model; on gfx1103 prefer frame-by-frame to avoid MIOpen/OOM instability.
            dev = device
            use_seq = not (dev == "cuda" and _is_gfx1103() and x_in.shape[0] > 1)
            if use_seq:
                with torch.inference_mode():
                    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp and dev == "cuda")
                    with ctx:
                        out_s = model(x_in.unsqueeze(0).to(dev), v_in.to(dev), return_aux=False)
                    ms = torch.sigmoid(out_s["mask_logits"][0].float())[:, 0]
                    del out_s
                if dev == "cuda":
                    torch.cuda.synchronize()
                return ms
            # frame-by-frame fallback for stability
            outs = []
            for ti in range(x_in.shape[0]):
                xi = x_in[ti:ti+1].unsqueeze(0).to(dev)
                vi = v_in.to(dev)
                with torch.inference_mode():
                    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp and dev == "cuda")
                    with ctx:
                        out_s = model(xi, vi, return_aux=False)
                    outs.append(torch.sigmoid(out_s["mask_logits"][0].float())[:, 0].detach().cpu())
                    del out_s
                if dev == "cuda":
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                    torch.cuda.empty_cache()
            return torch.cat(outs, dim=0)

        mask_mode = str(getattr(cfg, "mask_mode", "auto") or "auto")
        # gfx1103 ROCm/MIOpen stability: model mask pass is expensive/fragile at infer sizes.
        # Auto uses S^2 heuristic as primary detector; run model mask only when explicitly requested.
        need_model_mask = (mask_mode == "model") or (mask_mode == "auto" and not (device == "cuda" and _is_gfx1103()))
        if need_model_mask:
            try:
                mask_small = _run_mask_model(x_small, v_small)
            except RuntimeError as e:
                if device == "cuda" and is_oom(e):
                    raise
                if device == "cuda" and is_rocm_runtime_error(e):
                    # GPU-only policy: do not fallback to CPU. Retry once with safer GPU settings.
                    print(f"[infer][warn] GPU mask pass runtime error ({type(e).__name__}: {str(e)[:220]}); retrying once on GPU with safer settings.", file=sys.stderr, flush=True)
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                    empty_cache()
                    old_find = os.environ.get("MIOPEN_FIND_MODE")
                    os.environ["MIOPEN_FIND_MODE"] = "1"
                    try:
                        # Retry frame-by-frame on GPU (smaller MIOpen workspace pressure).
                        outs = []
                        for ti in range(x_small.shape[0]):
                            xi = x_small[ti:ti+1].unsqueeze(0).to(device)
                            vi = v_small.to(device)
                            with torch.inference_mode():
                                out_s = model(xi, vi, return_aux=False)
                            outs.append(torch.sigmoid(out_s["mask_logits"][0].float())[:, 0].detach().cpu())
                            del out_s
                            try:
                                torch.cuda.synchronize()
                            except Exception:
                                pass
                            empty_cache()
                        mask_small = torch.cat(outs, dim=0)
                    finally:
                        if old_find is None:
                            os.environ.pop("MIOPEN_FIND_MODE", None)
                        else:
                            os.environ["MIOPEN_FIND_MODE"] = old_find
                else:
                    raise
            mask_small = mask_small.to(device=torch.device("cpu"))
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
            model_mask_np = mask_full.detach().cpu().numpy().astype(np.float32)
        else:
            # Heuristic-only: skip model mask pass (major ROCm/MIOpen stability win on gfx1103).
            next_prev_masks.append(None)
            model_mask_np = np.zeros((t_count, h, w), dtype=np.float32)
            mask_full = torch.zeros((t_count, h, w), dtype=torch.float32)

        # Heuristic mask fallback/assist: spherical S2 block detector on THIS eye.
        heur_np = None
        frame_regions_s2: list[list[SphericalRegion]] = [[] for _ in range(t_count)]
        if cfg.mask_mode in ("auto", "heuristic"):
            heur_frames = []
            for ti in range(t_count):
                regs_s2, m_s2 = _detect_mosaic_s2_frame(orig_eye[ti], adapter, h, w, cfg, device=device)
                frame_regions_s2[ti] = regs_s2
                heur_frames.append(m_s2)
            heur_np = np.stack(heur_frames, axis=0).astype(np.float32)
            heur_np = heur_np * valid_np.astype(np.float32)[None, ...]
        else:
            frame_regions_s2 = [[] for _ in range(t_count)]
        # Keep model mask only as weak confidence inside S2-selected regions (avoid 2D-only decisions).
        if cfg.mask_mode == "heuristic" and heur_np is not None:
            comb = heur_np
        elif cfg.mask_mode == "model":
            comb = model_mask_np
        elif cfg.mask_mode == "auto" and heur_np is not None:
            # Heuristic leads on S^2; model can only support inside detected mosaic footprint.
            comb = np.where(heur_np > 0.0, np.maximum(heur_np, model_mask_np * 0.75), 0.0).astype(np.float32)
        else:
            comb = model_mask_np

        max_regions = max(1, int(cfg.max_regions or 100))
        min_regions = max(0, int(getattr(cfg, 'min_regions', 0) or 0))
        fixed_thr = bool(getattr(cfg, 'mask_threshold_fixed', False))
        score_for_thr = np.max(comb, axis=0) * valid_np.astype(np.float32)
        thr_used, thr_info = _select_threshold_for_eye_scores(
            [comb], [valid_np], adapter,
            min_regions=min_regions, max_regions=max_regions,
            default_thr=float(cfg.mask_threshold), fixed=fixed_thr,
            min_pixels=int(cfg.min_region_pixels),
        )
        mask_union = (score_for_thr >= thr_used) & valid_np

        frame_region_counts = []
        frame_regions: list[list[SphericalRegion]] = []
        eye_idx = len(next_prev_masks) - 1
        tracks = _track_state_get(track_state, eye_idx)
        det_counts = []
        for ti in range(comb.shape[0]):
            det_regs = frame_regions_s2[ti] if ti < len(frame_regions_s2) else []
            det_counts.append(len(det_regs))
            tracks, regs_t, _ = _s2_track_update(tracks, det_regs, frame_idx=int(frame_offset + ti))
            # No detection on this frame => no mask output (prevents ghost after real disappearance).
            # Track state is still updated above for re-association if mosaic reappears.
            if not det_regs:
                regs_t = []
            # cap
            if len(regs_t) > max_regions:
                regs_t = regs_t[:max_regions]
            frame_regions.append(regs_t)
            frame_region_counts.append(len(regs_t))
        _track_state_set(track_state, eye_idx, tracks)
        stats.setdefault("frame_region_counts", []).extend(frame_region_counts)
        stats.setdefault("eye_region_counts", []).append({"eye": eye_idx, "per_frame": frame_region_counts})
        stats.setdefault("thresholds", []).append({
            "eye": eye_idx, "thr": float(thr_used), "mode": thr_info.get("mode"),
            "min_regions": min_regions, "max_regions": max_regions,
            "counts": frame_region_counts,
        })
        # Union of per-frame spherical regions (from S2 detector + short-track prediction)
        regs = []
        seen = []
        for regs_t in frame_regions:
            for r in regs_t:
                dup = False
                for q in seen:
                    if float(angular_distance(r.center.reshape(1,3), q.center.reshape(1,3))[0]) < 0.5*max(r.rx,r.ry,q.rx,q.ry):
                        dup = True
                        break
                if not dup:
                    seen.append(r); regs.append(r)
        if len(regs) > max_regions:
            regs = regs[:max_regions]
        if not regs:
            # Fallback only for model-only mode or when user explicitly requests min_regions>0.
            # For S2 heuristic/auto, empty detections means "no mosaic" (avoid ghost mask).
            allow_fallback = (cfg.mask_mode == "model") or (min_regions > 0)
            if allow_fallback:
                regs = extract_regions_spherical(
                    (mask_union > 0).astype(np.uint8), dirs_full, adapter,
                    min_pixels=cfg.min_region_pixels, margin_deg=cfg.margin_deg, max_regions=max_regions,
                )
        print(
            f"[infer] eye={eye_idx} mask_regions_per_frame={frame_region_counts} "
            f"spherical_regions={len(regs)} thr={thr_used:.3f} mode={thr_info.get('mode')} "
            f"target_range=[{min_regions},{max_regions}] "
            f"per_eye_median={thr_info.get('per_eye_median_counts')} reason={thr_info.get('reason')}",
            file=sys.stderr, flush=True,
        )
        stats["mask_pixels"] += int(mask_union.sum())
        stats["regions"] += int(max(frame_region_counts) if frame_region_counts else 0)
        # accumulate per-frame full-SBS mask for optional export (preserve exact frame order)
        if len(export_masks_full) == 0:
            export_masks_full = [None] * t_count  # type: ignore[list-item]
        # Export binary mask from per-frame S2 regions (what detector/track selected), fallback to threshold mask only when allowed.
        allow_mask_fallback = (cfg.mask_mode == "model") or (min_regions > 0)
        for ti in range(t_count):
            m = np.zeros((h, w), dtype=np.uint8)
            regs_ti = frame_regions[ti] if ti < len(frame_regions) else []
            if regs_ti:
                for reg in regs_ti:
                    sd = reg.signed_distance(dirs_full)
                    m[valid_np & (sd >= -math.radians(max(0.0, float(cfg.margin_deg))))] = 255
            elif allow_mask_fallback:
                m = (((comb[ti] >= float(thr_used)) & valid_np) * 255).astype(np.uint8)
            if export_masks_full[ti] is None:
                export_masks_full[ti] = m
            else:
                export_masks_full[ti] = np.concatenate([export_masks_full[ti], m], axis=1)
        out_eye = orig_eye.copy()

        # Restore on spherical tangent patches (no 2D equirect crop processing):
        # all temporal frames of a clustered ROI are processed in ONE model call,
        # integrated onto a spherical accumulation buffer with feather,
        # color match and overlap weighting, then seam-blended per eye.
        patch_size = _normalize_patch_size(cfg.tile_size, default=64)
        acc_rgb = torch.zeros((t_count, 3, h, w), dtype=torch.float32, device=device)
        acc_w = torch.zeros((t_count, 1, h, w), dtype=torch.float32, device=device)
        eye_tensor = torch.from_numpy(
            np.ascontiguousarray(orig_eye.transpose(0, 3, 1, 2))
        ).to(device=device, dtype=torch.float32)
        comb_t = torch.from_numpy(np.ascontiguousarray(comb)).to(device=device, dtype=torch.float32)
        feather = math.radians(max(0.0, cfg.feather_deg))
        # Determine restoration regions from per-frame detections (no ghost) by using union regs list;
        # but apply per-frame alpha from frame_regions so moving/disappearing mosaic is respected.
        has_frame_regions = any(len(rf) > 0 for rf in frame_regions)
        for reg in regs:
            dirs_patch = tangent_patch_directions(
                reg.center, reg.rx, reg.ry, patch_size, reg.rotation
            )
            grid_np, valid_patch = adapter.normalized_coords(dirs_patch)
            grid = torch.as_tensor(
                grid_np.astype(np.float32), device=device
            ).unsqueeze(0).expand(t_count, -1, -1, -1).contiguous()
            valid_2d = torch.as_tensor(
                valid_patch.astype(np.float32), device=device
            ).view(1, 1, patch_size, patch_size)
            # S2 focus from per-frame region geometry (tangent angular support) — not ERP bbox.
            sx_p, sy_p, front_p = reg.patch_uv(dirs_patch)
            reg_support_patch = torch.from_numpy(np.asarray(front_p & (sx_p * sx_p + sy_p * sy_p <= 1.0) & valid_patch, dtype=np.float32)).to(device=device).view(1, 1, patch_size, patch_size)

            with torch.no_grad():
                patch_seq = F.grid_sample(
                    eye_tensor, grid, mode="bilinear", padding_mode="border", align_corners=False
                ).unsqueeze(0)  # [1,T,3,P,P]
                mask_seq = F.grid_sample(
                    comb_t.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=False
                ).unsqueeze(0)  # [1,T,1,P,P]
                # per-frame focus from S2 region presence (prevents ghost when mosaic disappears/moves away)
                frame_focus = torch.zeros((1, t_count, 1, patch_size, patch_size), device=device, dtype=torch.float32)
                if has_frame_regions:
                    for ti in range(t_count):
                        regs_ti = frame_regions[ti] if ti < len(frame_regions) else []
                        active = False
                        for rr in regs_ti:
                            ang = float(angular_distance(rr.center.reshape(1,3), reg.center.reshape(1,3))[0])
                            if ang <= max(reg.rx, reg.ry, rr.rx, rr.ry) * 1.5:
                                active = True
                                break
                        if active:
                            frame_focus[0, ti, 0] = reg_support_patch[0, 0]
                else:
                    # fallback path (e.g. model-only/min_regions forced): use thresholded spherical mask only
                    frame_focus[0, :, 0] = (mask_seq[0, :, 0] > max(0.05, float(thr_used) * 0.5)).float() * reg_support_patch[0, 0]
                if float(frame_focus.max()) <= 0:
                    del patch_seq, mask_seq, frame_focus
                    continue
                # context focus: S2 mask plus local geodesic neighbourhood, gated by per-frame S2 activity
                focus = torch.clamp(frame_focus + (mask_seq > max(0.05, min(0.5, thr_used * 0.5))).float() * frame_focus, 0, 1)
                k = max(3, min(31, (patch_size // 20) * 2 + 1))
                kernel = torch.ones(1, 1, k, k, device=device, dtype=focus.dtype)
                focus_ctx = torch.clamp(
                    F.conv2d(focus.reshape(-1, 1, patch_size, patch_size), kernel, padding=k // 2),
                    0, 1,
                ).reshape(1, t_count, 1, patch_size, patch_size) * valid_2d.view(1, 1, 1, patch_size, patch_size)
                patch_in = patch_seq * torch.clamp(focus_ctx + frame_focus * 0.25, 0, 1)
                ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp and device == "cuda")
                with ctx:
                    out_r = model(
                        patch_in,
                        valid_2d.view(1, 1, 1, patch_size, patch_size).expand(1, t_count, 1, -1, -1),
                        return_aux=False,
                    )
                restored_seq = out_r["restored"][0].float().clamp(0, 1)
                mask_out = torch.sigmoid(out_r["mask_logits"][0].float())[:, :1]
                del out_r
            # Color match restored patch against original within mask focus.
            if cfg.color_match:
                fmask = focus_ctx[0, :, 0] > 0.5
                for ti in range(t_count):
                    sel = fmask[ti]
                    if int(sel.sum()) < 4:
                        continue
                    for c in range(3):
                        pv = restored_seq[ti, c][sel]
                        tv = patch_seq[0, ti, c][sel]
                        pm, ps = pv.mean(), pv.std(unbiased=False)
                        tm, ts = tv.mean(), tv.std(unbiased=False)
                        if float(ps) > 1e-4 and float(ts) > 1e-4:
                            restored_seq[ti, c] = (restored_seq[ti, c] - pm) / ps * ts + tm
                restored_seq = restored_seq.clamp(0, 1)
            last_patch_np = (
                restored_seq[-1].detach().cpu().numpy().transpose(1, 2, 0) * 255.0
            ).round().clip(0, 255).astype(np.uint8)
            last_patch_region = reg
            comp_mask = torch.clamp(
                torch.maximum(mask_seq[0] * frame_focus[0], mask_out * frame_focus[0]) * valid_2d.expand(t_count, 1, -1, -1),
                0, 1,
            )

            # Exact spherical inverse mapping from tangent patch to eye carrier.
            sx, sy, front = reg.patch_uv(dirs_full)
            rho = np.sqrt(sx * sx + sy * sy)
            inside = front & (rho <= 1.0) & valid_np
            if not inside.any():
                continue
            proj_grid = torch.as_tensor(
                np.stack([sx, sy], axis=-1).astype(np.float32), device=device
            ).unsqueeze(0)
            edge_ang = (1.0 - np.clip(rho, 0.0, 1.0)) * min(reg.rx, reg.ry)
            alpha_np = smoothstep(0.0, max(feather, 1e-5), edge_ang) * inside.astype(np.float64)
            alpha_geo = torch.as_tensor(alpha_np.astype(np.float32), device=device).unsqueeze(0).unsqueeze(0)
            for ti in range(t_count):
                proj_rgb = F.grid_sample(
                    restored_seq[ti:ti + 1], proj_grid,
                    mode="bilinear", padding_mode="border", align_corners=False,
                )
                proj_mask = F.grid_sample(
                    comp_mask[ti:ti + 1], proj_grid,
                    mode="bilinear", padding_mode="border", align_corners=False,
                )
                alpha = (alpha_geo * proj_mask.clamp(0, 1)).squeeze(0)
                acc_rgb[ti] += proj_rgb[0] * alpha
                acc_w[ti] += alpha
            stats["patches"] += 1
            del patch_seq, mask_seq, restored_seq, mask_out, comp_mask, patch_in

        if float(acc_w.max()) > 0:
            w = acc_w.clamp(0.0, 1.0)
            restored_avg = torch.where(acc_w > 1e-6, acc_rgb / acc_w.clamp_min(1e-6), eye_tensor)
            out_chw = eye_tensor * (1.0 - w) + restored_avg * w
        else:
            out_chw = eye_tensor
        out_chw = spherical_seam_blend(
            out_chw, eye_tensor, dirs_full, adapter, float(getattr(cfg, "seam_keep", 0.25))
        )
        out_eye = out_chw.detach().cpu().numpy().transpose(0, 2, 3, 1).astype(np.float32)
        del acc_rgb, acc_w, eye_tensor, comb_t, out_chw

        if want_preview:
            patch_vis = last_patch_np
            if patch_vis is None:
                # No mosaic region in this eye/frame: preview a spherical tangent
                # patch around the forward direction using the same projection.
                fb = SphericalRegion(
                    center=np.array([0.0, 0.0, 1.0]), rx=math.radians(12.0), ry=math.radians(12.0)
                )
                pdirs = tangent_patch_directions(fb.center, fb.rx, fb.ry, patch_size, 0.0)
                g_np, _ = adapter.normalized_coords(pdirs)
                g = torch.as_tensor(g_np.astype(np.float32), device=device).unsqueeze(0)
                eye_t = torch.from_numpy(
                    np.ascontiguousarray(orig_eye[-1].transpose(2, 0, 1))
                ).to(device=device, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    ft = F.grid_sample(
                        eye_t, g, mode="bilinear", padding_mode="border", align_corners=False
                    )
                patch_vis = (
                    ft[0].detach().cpu().numpy().transpose(1, 2, 0) * 255.0
                ).round().clip(0, 255).astype(np.uint8)
            orig_u8 = (np.clip(orig_eye[-1], 0, 1) * 255).astype(np.uint8)
            rest_u8 = (np.clip(out_eye[-1], 0, 1) * 255).astype(np.uint8)
            seam_u8 = np.clip(
                np.abs(rest_u8.astype(np.float32) - orig_u8.astype(np.float32)) * 3.0, 0, 255
            ).astype(np.uint8)
            preview = {
                "input": orig_u8,
                "restored_full": rest_u8,
                "mask_full": (np.clip(mask_full[-1].detach().cpu().numpy(), 0, 1) * 255).astype(np.uint8),
                "mask": (np.clip(comb[-1], 0, 1) * 255).astype(np.uint8),
                "spherical_patch": patch_vis,
                "seam_diff": seam_u8,
                "orig_frame": orig_u8,
                "frame": rest_u8,
                "region": last_patch_region.to_dict() if last_patch_region is not None else None,
            }
        out_eyes.append(out_eye)
    combined = adapter.combine_eyes(out_eyes)
    out_u8 = np.clip(combined * 255.0 + 0.5, 0, 255).astype(np.uint8)
    # Attach per-frame full SBS masks for optional export (popped by run_inference).
    if export_masks_full and any(m is not None for m in export_masks_full):
        stats["_export_masks"] = [np.asarray(m, dtype=np.uint8) if m is not None else np.zeros(out_u8.shape[1:3], dtype=np.uint8) for m in export_masks_full]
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
    _configure_runtime_for_device(device)
    if device == "cpu" and (cfg.device or "auto").lower() != "cpu":
        # Explicit: do not silently run infer on CPU when GPU was requested/auto.
        raise RuntimeError("ROCm/CUDA GPU unavailable for infer (CPU fallback is disabled). Check ROCm/PyTorch device visibility.")
    device_note = "native device"
    precision, use_amp = _resolve_precision(cfg.precision, device)
    if device == "cuda" and _is_gfx1103():
        # Extra safety for gfx1103 shared-memory iGPU.
        os.environ.setdefault("HIP_LAUNCH_BLOCKING", "0")
        try:
            import torch
            # Avoid large benchmark/search behavior; deterministic not required for infer.
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = False
                torch.backends.cudnn.allow_tf32 = False
        except Exception:
            pass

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
    track_state: dict[int, list[dict[str, Any]]] = {}
    export_frames_done = 0
    mask_exporter = None
    try:
        if bool(getattr(cfg, "export_masks", False)):
            from .mask_export import MaskFrameExporter
            exdir = getattr(cfg, "export_masks_dir", None) or str(output.with_name(output.stem + "_masks"))
            mask_exporter = MaskFrameExporter(exdir, stride=int(getattr(cfg, "export_masks_stride", 1) or 1), enabled=True)
            print(f"[infer] export_masks enabled -> {exdir} (stride={mask_exporter.stride})", file=sys.stderr, flush=True)
        with FFmpegChunkReader(source, width, height, info["width"], info["height"]) as reader:
            for chunk in reader.chunks(max(1, cfg.chunk_size)):
                # OOM-safe recursive processing: split temporal chunk, then reduce patch size.
                chunk_size = max(1, cfg.chunk_size)
                patch_size = int(max(8, cfg.tile_size))
                pending = [(chunk, patch_size, export_frames_done)]
                outs: list[np.ndarray] = []
                while pending:
                    cur, ps, cur_offset = pending.pop(0)
                    try:
                        # Snapshot mutable state so OOM retry does not advance tracks twice.
                        from .spherical_track import clone_tracks
                        track_state_try = {int(k): clone_tracks(v) for k, v in (track_state or {}).items()}
                        prev_masks_try = None if prev_eye_masks is None else [pm.clone() if hasattr(pm, "clone") else np.array(pm, copy=True) for pm in prev_eye_masks]
                        out_u8, pv, st, next_prev = _process_chunk_eyes(
                            cur, adapter, model, cfg, device, use_amp, ps,
                            want_preview=progress_cb is not None or bool(cfg.save_preview),
                            prev_eye_masks=prev_masks_try,
                            track_state=track_state_try,
                            frame_offset=cur_offset,
                        )
                        export_masks = st.pop("_export_masks", None)
                        # Commit only after successful processing (no export/write on OOM retry).
                        outs.append(out_u8)
                        stats_last = st
                        prev_eye_masks = next_prev
                        track_state = track_state_try
                        if pv is not None:
                            preview_last = pv
                        # export original input+mask pairs (after successful processing only)
                        if mask_exporter is not None and export_masks:
                            for fi in range(len(out_u8)):
                                idx = cur_offset + fi
                                try:
                                    src_fr = cur[fi]
                                    if not isinstance(src_fr, np.ndarray):
                                        src_fr = np.asarray(src_fr)
                                    if src_fr.dtype != np.uint8:
                                        src_fr = np.clip(src_fr.astype(np.float32) * (255.0 if float(src_fr.max()) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
                                except Exception:
                                    src_fr = out_u8[fi]
                                m = export_masks[fi] if fi < len(export_masks) else None
                                if m is None:
                                    continue
                                mask_exporter.save(idx, src_fr, m, meta={"source": str(source.name), "chunk_frames": len(cur)})
                        export_frames_done = cur_offset + len(out_u8)
                        if ps != int(max(8, cfg.tile_size)):
                            oom_reductions.append(f"tile_size->{ps}")
                    except Exception as exc:
                        rt_err = is_rocm_runtime_error(exc)
                        oom = is_oom(exc)
                        if not (oom or (rt_err and device == "cuda")):
                            raise
                        empty_cache()
                        # ROCm/MIOpen runtime failures: no CPU fallback (per project policy).
                        # Retry with smaller chunk/tile on GPU; if already minimal, surface error.
                        if rt_err and device == "cuda" and not oom:
                            print(f"[infer][warn] ROCm runtime error ({type(exc).__name__}: {str(exc)[:220]}); retrying with smaller GPU workload (no CPU fallback).", file=sys.stderr, flush=True)
                            try:
                                torch.cuda.synchronize()
                            except Exception:
                                pass
                            empty_cache()
                            if len(cur) > 1:
                                mid = len(cur) // 2
                                left = cur[:mid]
                                right = cur[mid:]
                                oom_reductions.append(f"runtime chunk {len(cur)}->{len(left)}+{len(right)}")
                                pending = [(left, ps, cur_offset), (right, ps, cur_offset + len(left))] + pending
                                continue
                            elif ps > 16:
                                new_ps = max(8, ps // 2)
                                oom_reductions.append(f"runtime tile_size {ps}->{new_ps}")
                                pending = [(cur, new_ps, cur_offset)] + pending
                                continue
                            raise
                        if len(cur) > 1:
                            mid = len(cur) // 2
                            left = cur[:mid]
                            right = cur[mid:]
                            oom_reductions.append(f"chunk {len(cur)}->{len(left)}+{len(right)}")
                            # keep original offset for left; right follows after left.
                            pending = [(left, ps, cur_offset), (right, ps, cur_offset + len(left))] + pending
                        elif ps > 16:
                            new_ps = max(8, ps // 2)
                            oom_reductions.append(f"tile_size {ps}->{new_ps}")
                            pending = [(cur, new_ps, cur_offset)] + pending
                        else:
                            raise RuntimeError(
                                "GPU out of memory/runtime failure even at minimum chunk/tile. Reduce resolution or restart ROCm runtime (no CPU fallback)."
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
        if mask_exporter is not None:
            try:
                mask_exporter.close()
            except Exception:
                pass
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
            "export_masks_dir": (str(getattr(cfg, "export_masks_dir", None) or output.with_name(output.stem + "_masks")) if bool(getattr(cfg, "export_masks", False)) else None),
            "exported_mask_frames": export_frames_done if bool(getattr(cfg, "export_masks", False)) else 0,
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
