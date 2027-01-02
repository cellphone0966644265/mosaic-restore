"""Spherical synthetic mosaic generator (train-time data corruption).

Mosaic regions are generated on the sphere with smooth trajectories across a
chunk, converted to spherical masks/alpha at every frame and only then applied
to the ERP sample carrier.  Artifacts: angular pixelation, spherical
directional blur, quantization and JPEG/bitrate artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import io
import math
from typing import Any

import numpy as np

from .spherical import (
    SphericalRegion,
    angles_from_dirs,
    angular_distance,
    dir_from_tangent,
    dirs_from_angles,
    make_random_region,
    normalize,
    sample_regions,
    tangent_frame,
)


@dataclass
class GeneratorConfig:
    min_regions: int = 1
    max_regions: int = 20
    zero_prob: float = 0.10
    margin_deg: float = 1.5
    feather_deg: float = 1.0
    block_deg_range: tuple[float, float] = (1.2, 8.0)
    near_far_near_prob: float = 0.5
    near_far_pair_prob: float = 0.5
    motion_deg_per_frame: tuple[float, float] = (0.15, 1.2)
    region_radius_near_deg: tuple[float, float] = (9.0, 20.0)
    region_radius_far_deg: tuple[float, float] = (3.5, 8.0)
    artifact_weights: dict[str, float] = field(
        default_factory=lambda: {"pixelate": 0.60, "blur": 0.18, "quantize": 0.08, "jpeg": 0.14}
    )


@dataclass
class MosaicTrack:
    kind: str
    center0: np.ndarray
    rx: float
    ry: float
    rotation0: float
    rotation_speed: float
    vel_a: float
    vel_b: float
    artifact: str
    artifact_params: dict[str, Any] = field(default_factory=dict)
    polygon_uv: np.ndarray | None = None
    mode: str = "near"

    def region_at(self, t: int, adapter: Any, rng_offset: float = 0.0) -> SphericalRegion:
        a = self.vel_a * t + 0.15 * self.rx * math.sin(rng_offset + 0.7 * t)
        b = self.vel_b * t + 0.15 * self.ry * math.cos(rng_offset + 0.6 * t)
        center = dir_from_tangent(a, b, self.center0)
        # Clamp trajectory inside the valid spherical domain.
        if not bool(adapter.in_domain(center[None, :])[0]):
            center = self.center0
        rot = self.rotation0 + self.rotation_speed * t
        if self.kind == "polygon" and self.polygon_uv is not None:
            cr, sr = math.cos(rot), math.sin(rot)
            u = self.polygon_uv[:, 0]
            v = self.polygon_uv[:, 1]
            a_v = u * cr - v * sr
            b_v = u * sr + v * cr
            verts = dir_from_tangent(a_v, b_v, center)
            return SphericalRegion(
                center=center,
                rx=self.rx,
                ry=self.ry,
                rotation=rot,
                kind="polygon",
                vertices=verts,
            )
        return SphericalRegion(
            center=center,
            rx=self.rx,
            ry=self.ry,
            rotation=rot,
            kind="cap" if self.kind == "cap" else "ellipse",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "center0": self.center0.tolist(),
            "rx_deg": math.degrees(self.rx),
            "ry_deg": math.degrees(self.ry),
            "rotation0": self.rotation0,
            "artifact": self.artifact,
            "artifact_params": self.artifact_params,
            "mode": self.mode,
            "vel_deg": [math.degrees(self.vel_a), math.degrees(self.vel_b)],
        }


class SphericalSyntheticMosaicGenerator:
    def __init__(self, adapter: Any, config: GeneratorConfig | None = None, seed: int = 1234) -> None:
        self.adapter = adapter
        self.config = config or GeneratorConfig()
        self.rng = np.random.default_rng(seed)

    # -- trajectories ------------------------------------------------------
    def sample_tracks(self, num_frames: int) -> list[MosaicTrack]:
        cfg = self.config
        if self.rng.random() < cfg.zero_prob:
            return []
        max_r = max(1, int(cfg.max_regions))
        min_r = max(1, int(getattr(cfg, "min_regions", 1)))
        min_r = min(min_r, max_r)
        # Allow 0..max; zero already handled separately
        n_regions = int(self.rng.integers(min_r, max_r + 1))
        if min_r < 2 <= max_r and self.rng.random() < 0.25:
            n_regions = int(self.rng.integers(2, max_r + 1))
        tracks: list[MosaicTrack] = []
        used_centers: list[np.ndarray] = []
        modes: list[str] = [
            "near" if self.rng.random() < cfg.near_far_near_prob else "far"
            for _ in range(n_regions)
        ]
        if n_regions >= 2 and self.rng.random() < cfg.near_far_pair_prob:
            # Guarantee mixed depth: at least one near (large) and one far (small) region.
            modes[0] = "near" if self.rng.random() < 0.5 else "far"
            modes[1] = "far" if modes[0] == "near" else "near"
        for i in range(n_regions):
            mode = modes[i]
            radius_cfg = cfg.region_radius_near_deg if mode == "near" else cfg.region_radius_far_deg
            region = make_random_region(
                self.rng,
                self.adapter,
                mode=mode,
                radius_deg=radius_cfg,
            )
            # Avoid exact duplicates when multiple regions are sampled
            for _ in range(20):
                if all(float(angular_distance(region.center, c)) > 0.12 for c in used_centers):
                    break
                region = make_random_region(
                    self.rng, self.adapter, mode=mode, radius_deg=radius_cfg
                )
            used_centers.append(region.center)

            # random motion tangent vector per frame
            motion = math.radians(float(self.rng.uniform(*cfg.motion_deg_per_frame)))
            ang = float(self.rng.uniform(0, 2 * math.pi))
            vel_a = motion * math.cos(ang)
            vel_b = motion * math.sin(ang)
            # Ensure trajectory stays inside domain; clamp velocity if needed
            for t in (1, max(2, num_frames - 1)):
                probe = dir_from_tangent(vel_a * t, vel_b * t, region.center)
                if not bool(self.adapter.in_domain(probe[None, :])[0]):
                    vel_a, vel_b = -vel_a * 0.5, -vel_b * 0.5
                    break

            names = list(cfg.artifact_weights.keys())
            probs = np.array([cfg.artifact_weights[k] for k in names], dtype=np.float64)
            probs = probs / probs.sum()
            artifact = str(self.rng.choice(names, p=probs))
            params: dict[str, Any] = {}
            if artifact == "pixelate":
                params["block_deg"] = float(self.rng.uniform(*cfg.block_deg_range))
            elif artifact == "blur":
                params["angle_deg"] = float(self.rng.uniform(0, 180))
                params["length_deg"] = float(self.rng.uniform(2.5, 7.0))
                params["steps"] = 5
            elif artifact == "quantize":
                params["levels"] = int(self.rng.integers(3, 8))
            elif artifact == "jpeg":
                params["quality"] = int(self.rng.integers(8, 35))

            track = MosaicTrack(
                kind=region.kind,
                center0=region.center,
                rx=region.rx,
                ry=region.ry,
                rotation0=region.rotation,
                rotation_speed=float(self.rng.uniform(-0.05, 0.05)),
                vel_a=float(vel_a),
                vel_b=float(vel_b),
                artifact=artifact,
                artifact_params=params,
                polygon_uv=self._polygon_uv(region),
                mode=mode,
            )
            tracks.append(track)
        return tracks

    @staticmethod
    def _polygon_uv(region: SphericalRegion) -> np.ndarray | None:
        if region.kind != "polygon" or region.vertices is None:
            return None
        from .spherical import dirs_to_tangent

        a, b, _ = dirs_to_tangent(region.vertices, region.center)
        cr, sr = math.cos(region.rotation), math.sin(region.rotation)
        u = a * cr + b * sr
        v = -a * sr + b * cr
        return np.stack([u, v], axis=-1)

    def generate(
        self,
        clean_frames: np.ndarray,
        tracks: list[MosaicTrack] | None = None,
    ) -> dict[str, Any]:
        """Apply spherical synthetic mosaic to clean frames.

        clean_frames: float array [T, H, W, 3] in [0, 1] for ONE eye.
        Returns dict with corrupted, mask [T,H,W] bool, alpha [T,H,W],
        tracks (metadata) and regions_per_frame.
        """
        x = np.asarray(clean_frames, dtype=np.float32)
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError(f"expected [T,H,W,3], got {x.shape}")
        t_count, h, w, _ = x.shape
        dirs = self.adapter.directions(h, w)
        if tracks is None:
            tracks = self.sample_tracks(t_count)
        margin = math.radians(self.config.margin_deg)
        feather = math.radians(self.config.feather_deg)
        out = x.copy()
        union_mask = np.zeros((t_count, h, w), dtype=bool)
        union_alpha = np.zeros((t_count, h, w), dtype=np.float32)
        regions_per_frame: list[list[SphericalRegion]] = [[] for _ in range(t_count)]

        for idx, track in enumerate(tracks):
            for t in range(t_count):
                region = track.region_at(t, self.adapter, rng_offset=float(idx) * 1.3)
                regions_per_frame[t].append(region)
                cov, alpha, _ = region.coverage(dirs, margin=margin, feather=feather)
                if not np.any(cov):
                    continue
                union_mask[t] |= cov
                union_alpha[t] = np.maximum(union_alpha[t], alpha.astype(np.float32))
                frame = out[t]
                artifact_img = self._apply_artifact(frame, cov, track.artifact, track.artifact_params)
                a = alpha[..., None].astype(np.float32)
                out[t] = frame * (1.0 - a) + artifact_img * a
        return {
            "corrupted": np.clip(out, 0.0, 1.0),
            "mask": union_mask,
            "alpha": np.clip(union_alpha, 0.0, 1.0),
            "tracks": [tr.to_dict() for tr in tracks],
            "regions_per_frame": regions_per_frame,
            "dirs": dirs,
        }

    # -- artifacts (all masking decisions use spherical coverage) ----------
    def _apply_artifact(
        self, frame: np.ndarray, coverage: np.ndarray, artifact: str, params: dict[str, Any]
    ) -> np.ndarray:
        if artifact == "pixelate":
            return apply_pixelation_spherical(frame, self.adapter, coverage, params["block_deg"])
        if artifact == "blur":
            return apply_directional_blur_spherical(
                frame,
                coverage,
                params["angle_deg"],
                params["length_deg"],
                params.get("steps", 5),
                adapter=self.adapter,
            )
        if artifact == "quantize":
            return apply_quantization_spherical(frame, coverage, params["levels"])
        if artifact == "jpeg":
            return apply_jpeg_artifacts_spherical(frame, coverage, params["quality"])
        raise ValueError(f"unknown artifact {artifact}")


# ---------------------------------------------------------------------------
# Artifact functions on the sphere
# ---------------------------------------------------------------------------
def apply_pixelation_spherical(
    frame: np.ndarray, adapter: Any, coverage: np.ndarray, block_deg: float
) -> np.ndarray:
    """Angular block pixelation: block grid is defined in lon/lat radians."""
    img = np.asarray(frame, dtype=np.float32)
    h, w = coverage.shape
    if not np.any(coverage):
        return img.copy()
    dirs = adapter.directions(h, w)
    lon, lat = angles_from_dirs(dirs)
    block = math.radians(max(block_deg, 0.1))
    lon_idx = np.floor((lon + adapter.lon_span / 2.0) / block).astype(np.int64)
    lat_idx = np.floor((lat + adapter.lat_span / 2.0) / block).astype(np.int64)
    # offset seed per frame-independent grid
    keys = lat_idx * 10007 + lon_idx
    ys, xs = np.nonzero(coverage)
    covered_keys = keys[ys, xs]
    uniq, inv = np.unique(covered_keys, return_inverse=True)
    out = img.copy()
    vals = img[ys, xs]
    sums = np.zeros((len(uniq), 3), dtype=np.float64)
    np.add.at(sums, inv, vals)
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    means = (sums / np.maximum(counts[:, None], 1.0)).astype(np.float32)
    out[ys, xs] = means[inv]
    return out


def _spherical_shift_sample(frame: np.ndarray, adapter: Any, da: float, db: float) -> np.ndarray:
    """Sample frame shifted by angular offsets (da, db) on the sphere."""
    import torch

    h, w = frame.shape[:2]
    dirs = adapter.directions(h, w)
    lon, lat = angles_from_dirs(dirs)
    # longitude offsets shrink with latitude to approximate angular shift
    lon2 = lon + da / np.maximum(np.cos(lat), 0.25)
    lat2 = np.clip(lat + db, -adapter.lat_span / 2.0, adapter.lat_span / 2.0)
    shifted_dirs = dirs_from_angles(lon2, lat2)
    grid, valid = adapter.normalized_coords(shifted_dirs)
    # invalid samples use original coordinate rather than leaking outside sphere
    grid = np.where(valid[..., None] | adapter.wrap_lon, grid, adapter.normalized_coords(dirs)[0])
    t = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1))).float().unsqueeze(0)
    g = torch.from_numpy(np.ascontiguousarray(grid.astype(np.float32))).unsqueeze(0)
    sampled = torch.nn.functional.grid_sample(
        t, g, mode="bilinear", padding_mode="border", align_corners=False
    )
    return sampled.squeeze(0).permute(1, 2, 0).cpu().numpy()


def apply_directional_blur_spherical(
    frame: np.ndarray,
    coverage: np.ndarray,
    angle_deg: float,
    length_deg: float,
    steps: int = 5,
    adapter: Any | None = None,
) -> np.ndarray:
    """Spherical directional blur along an angular line on the sphere."""
    img = np.asarray(frame, dtype=np.float32)
    if not np.any(coverage):
        return img.copy()
    if adapter is None:
        # recover geometry from coverage caller is expected to pass adapter;
        # fall back to a mild local average in-place (still no 2-D mask logic)
        return img.copy()
    angle = math.radians(angle_deg)
    length = math.radians(length_deg)
    acc = np.zeros_like(img)
    n = max(1, int(steps))
    for i in range(n):
        frac = (i / (n - 1) - 0.5) if n > 1 else 0.0
        da = math.cos(angle) * length * frac
        db = math.sin(angle) * length * frac
        acc += _spherical_shift_sample(img, adapter, da, db)
    return acc / n


def apply_quantization_spherical(frame: np.ndarray, coverage: np.ndarray, levels: int) -> np.ndarray:
    img = np.asarray(frame, dtype=np.float32)
    levels = max(2, int(levels))
    q = np.round(img * (levels - 1)) / (levels - 1)
    out = img.copy()
    out[coverage] = q[coverage]
    return out


def apply_jpeg_artifacts_spherical(
    frame: np.ndarray, coverage: np.ndarray, quality: int
) -> np.ndarray:
    from PIL import Image

    img = np.asarray(frame, dtype=np.float32)
    if not np.any(coverage):
        return img.copy()
    u8 = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="JPEG", quality=max(1, int(quality)))
    buf.seek(0)
    dec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    out = img.copy()
    out[coverage] = dec[coverage]
    return out
