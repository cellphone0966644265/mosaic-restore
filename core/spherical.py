"""Spherical-first geometry, masks, regions and tangent patch sampling.

Everything in this module is defined in terms of unit direction vectors on
S^2 and angular distances.  Rectangular ERP arrays are only sample carriers;
all spatial decisions use spherical angles and geodesic relations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable

import numpy as np

EPS = 1e-8


# ---------------------------------------------------------------------------
# Basic angle / vector helpers
# ---------------------------------------------------------------------------
def wrap_lon(angle: np.ndarray | float) -> np.ndarray:
    a = np.asarray(angle, dtype=np.float64)
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def clamp_lat(angle: np.ndarray | float) -> np.ndarray:
    a = np.asarray(angle, dtype=np.float64)
    return np.clip(a, -np.pi / 2.0, np.pi / 2.0)


def dirs_from_angles(theta: np.ndarray | float, phi: np.ndarray | float) -> np.ndarray:
    theta = np.asarray(theta, dtype=np.float64)
    phi = clamp_lat(phi)
    c = np.cos(phi)
    return np.stack([c * np.sin(theta), np.sin(phi), c * np.cos(theta)], axis=-1)


def angles_from_dirs(dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = normalize(dirs)
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1.0, 1.0))
    return lon, lat


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, EPS)


def angular_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Geodesic angle in radians between unit vectors (broadcasting)."""
    a = normalize(a)
    b = normalize(b)
    dot = np.sum(a * b, axis=-1)
    cross = np.cross(a, b)
    cn = np.linalg.norm(cross, axis=-1)
    return np.arctan2(cn, dot)


def tangent_frame(center: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal (center, east, north) frame at a sphere direction."""
    c = normalize(np.asarray(center, dtype=np.float64).reshape(3))
    up = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(up, c))) > 0.98:
        up = np.array([1.0, 0.0, 0.0])
    east = normalize(np.cross(up, c))
    north = normalize(np.cross(c, east))
    return c, east, north


def dir_from_tangent(a: np.ndarray | float, b: np.ndarray | float, center: np.ndarray) -> np.ndarray:
    """Azimuthal-equidistant exponential map from tangent angular offsets."""
    c, east, north = tangent_frame(center)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rho = np.sqrt(a * a + b * b)
    # sin(rho)/rho with Taylor fallback near zero
    sinc = np.where(rho < 1e-6, 1.0 - rho * rho / 6.0, np.sin(rho) / np.maximum(rho, EPS))
    d = c[None, :] * np.cos(rho)[..., None] + (
        east[None, :] * a[..., None] + north[None, :] * b[..., None]
    ) * sinc[..., None]
    return normalize(d)


def dirs_to_tangent(
    dirs: np.ndarray, center: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse exponential map: return (a, b, front_mask)."""
    c, east, north = tangent_frame(center)
    d = normalize(dirs)
    dc = np.sum(d * c, axis=-1)
    front = dc > 1e-6
    tangent = d - c * dc[..., None]
    tnorm = np.linalg.norm(tangent, axis=-1)
    rho = np.arctan2(tnorm, dc)
    sa = np.sum(tangent * east, axis=-1)
    sb = np.sum(tangent * north, axis=-1)
    scale = np.where(tnorm > 1e-8, rho / np.maximum(tnorm, EPS), 0.0)
    a = sa * scale
    b = sb * scale
    return a, b, front


def smoothstep(edge0: float, edge1: float, x: Any) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if abs(edge1 - edge0) < 1e-12:
        return (x >= edge1).astype(np.float64)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Spherical regions (cap / ellipse / polygon)
# ---------------------------------------------------------------------------
@dataclass
class SphericalRegion:
    """A region on the sphere bounded by angular geometry around ``center``.

    ``kind``:
      * "cap":     spherical cap radius rx == ry
      * "ellipse": spherical ellipse with tangent semi-axes rx, ry and rotation
      * "polygon": convex spherical polygon with vertices on S^2
    All angles are in radians.
    """

    center: np.ndarray
    rx: float
    ry: float
    rotation: float = 0.0
    kind: str = "ellipse"
    vertices: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.center = normalize(np.asarray(self.center, dtype=np.float64).reshape(3))
        if self.kind == "cap":
            self.ry = self.rx
        if self.kind == "polygon":
            if self.vertices is None or len(self.vertices) < 3:
                raise ValueError("polygon region requires >= 3 vertices")
            self.vertices = normalize(np.asarray(self.vertices, dtype=np.float64))
            self.rx = max(float(self.rx), 1e-4)
            self.ry = max(float(self.ry), 1e-4)

    # -- local coordinates -------------------------------------------------
    def tangent_params(self, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return tangent azimuthal coords (a,b) and front mask."""
        return dirs_to_tangent(dirs, self.center)

    def patch_uv(self, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalized [-1,1] patch coordinates (sx, sy) plus front mask.

        sx grows left->right and sy grows top->bottom (image/grid_sample
        convention), so tangent_patch_directions and patch_uv are exact inverses.
        """
        a, b, front = self.tangent_params(dirs)
        cr, sr = math.cos(self.rotation), math.sin(self.rotation)
        u = a * cr + b * sr
        v = -a * sr + b * cr
        return u / max(self.rx, EPS), -v / max(self.ry, EPS), front

    def signed_distance(self, dirs: np.ndarray) -> np.ndarray:
        """Approximate signed angular distance in radians; positive = inside."""
        dirs = normalize(dirs)
        if self.kind == "polygon" and self.vertices is not None:
            n_edges = len(self.vertices)
            best = np.full(dirs.shape[:-1], np.pi, dtype=np.float64)
            for i in range(n_edges):
                v0 = self.vertices[i]
                v1 = self.vertices[(i + 1) % n_edges]
                n = normalize(np.cross(v0, v1))
                if np.dot(self.center, n) < 0:
                    n = -n
                sd = np.arcsin(np.clip(np.sum(dirs * n, axis=-1), -1.0, 1.0))
                best = np.minimum(best, sd)
            return best
        sx, sy, front = self.patch_uv(dirs)
        rho = np.sqrt(sx * sx + sy * sy)
        sd = (1.0 - rho) * min(self.rx, self.ry)
        return np.where(front, sd, -np.pi)

    def angular_radius(self) -> float:
        if self.kind == "polygon" and self.vertices is not None:
            return float(np.max(angular_distance(self.center[None, :], self.vertices)))
        return float(max(self.rx, self.ry))

    def coverage(
        self, dirs: np.ndarray, margin: float = 0.0, feather: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (binary_coverage, soft_alpha, signed_distance) on the sphere."""
        sd = self.signed_distance(dirs)
        cov = sd >= -margin
        if feather > 1e-9:
            alpha = smoothstep(-margin, -margin + feather, sd)
        else:
            alpha = cov.astype(np.float64)
        # Explicitly ensure nothing outside the spherical sample domain is selected.
        if self.kind == "polygon" and self.vertices is not None:
            front = (np.sum(normalize(dirs) * self.center, axis=-1) > 1e-6)
        else:
            _, _, front = self.patch_uv(dirs)
        cov = cov & front
        alpha = np.where(front, alpha, 0.0)
        return cov, alpha, sd

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "center": self.center.tolist(),
            "rx": float(self.rx),
            "ry": float(self.ry),
            "rotation": float(self.rotation),
        }
        if self.vertices is not None:
            out["vertices"] = self.vertices.tolist()
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SphericalRegion":
        return cls(
            center=np.asarray(data["center"], dtype=np.float64),
            rx=float(data.get("rx", data.get("radius", 0.1))),
            ry=float(data.get("ry", data.get("radius", data.get("rx", 0.1)))),
            rotation=float(data.get("rotation", 0.0)),
            kind=data.get("kind", "ellipse"),
            vertices=np.asarray(data["vertices"], dtype=np.float64)
            if data.get("vertices") is not None
            else None,
        )


def tangent_patch_directions(
    center: np.ndarray,
    rx: float,
    ry: float,
    size: int,
    rotation: float = 0.0,
) -> np.ndarray:
    """Directions for a tangent patch sampling a spherical ellipse region.

    Returns array (size, size, 3).  The inverse mapping is
    ``SphericalRegion(center, rx, ry, rotation).patch_uv(dirs)``.
    """
    if size <= 0:
        raise ValueError("patch size must be positive")
    s = (np.arange(size, dtype=np.float64) + 0.5) / size * 2.0 - 1.0
    sx, sy = np.meshgrid(s, s)  # sy rows increasing downward
    # Patch y increases downward, i.e. toward -north; keep consistent with patch_uv
    u = sx * rx
    v = -sy * ry
    cr, sr = math.cos(rotation), math.sin(rotation)
    a = u * cr - v * sr
    b = u * sr + v * cr
    return dir_from_tangent(a, b, center)


def sample_regions(
    regions: Iterable[SphericalRegion],
    dirs: np.ndarray,
    margin: float = 0.0,
    feather: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine multiple spherical regions into a union coverage and alpha map."""
    coverage = np.zeros(dirs.shape[:-1], dtype=bool)
    alpha = np.zeros(dirs.shape[:-1], dtype=np.float64)
    for region in regions:
        cov, a, _ = region.coverage(dirs, margin=margin, feather=feather)
        coverage |= cov
        alpha = np.maximum(alpha, a)
    return coverage, alpha


# ---------------------------------------------------------------------------
# Mask morphology / boundary keys on the sphere
# ---------------------------------------------------------------------------
def spherical_gradient(mask: np.ndarray, wrap_lon: bool) -> np.ndarray:
    """Angular neighbour gradient of a spherical field sampled on ERP."""
    m = np.asarray(mask, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError("mask must be 2-D")
    if wrap_lon:
        gx = 0.5 * (np.roll(m, -1, axis=1) - np.roll(m, 1, axis=1))
    else:
        gx = np.zeros_like(m)
        gx[:, 1:-1] = 0.5 * (m[:, 2:] - m[:, :-2])
        gx[:, 0] = m[:, 1] - m[:, 0]
        gx[:, -1] = m[:, -1] - m[:, -2]
    gy = np.zeros_like(m)
    gy[1:-1, :] = 0.5 * (m[2:, :] - m[:-2, :])
    gy[0, :] = m[1, :] - m[0, :]
    gy[-1, :] = m[-1, :] - m[-2, :]
    return np.sqrt(gx * gx + gy * gy)


def mask_boundary_spherical(mask: np.ndarray, wrap_lon: bool, threshold: float = 0.08) -> np.ndarray:
    """Binary boundary key of a mask using spherical neighbour differences."""
    g = spherical_gradient(mask, wrap_lon)
    return g > threshold


def dilate_mask_spherical(
    mask: np.ndarray,
    wrap_lon: bool,
    radius_deg: float,
    lon_span_deg: float,
    lat_span_deg: float,
) -> np.ndarray:
    """Angular dilation on the spherical grid.

    Offsets are computed in angular (lon/lat) units and wrapped around the
    longitude seam when the adapter covers 360°.  Pixels outside the spherical
    domain remain False (never painted outside the sphere).
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError("mask must be 2-D")
    h, w = m.shape
    if radius_deg <= 0:
        return m.copy()
    lon_step = lon_span_deg / w
    lat_step = lat_span_deg / h
    rx = max(1, int(math.ceil(radius_deg / max(lon_step, 1e-6))))
    ry = max(1, int(math.ceil(radius_deg / max(lat_step, 1e-6))))
    out = np.zeros_like(m)
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            # angular distance of the offset in degrees
            da = dx * lon_step
            db = dy * lat_step
            if da * da + db * db > radius_deg * radius_deg + 1e-9:
                continue
            shifted = _shift_spherical(m, dy, dx, wrap_lon)
            out |= shifted
    return out


def _shift_spherical(m: np.ndarray, dy: int, dx: int, wrap_lon: bool) -> np.ndarray:
    h, w = m.shape
    if wrap_lon:
        src = np.roll(m, -dx, axis=1)
    else:
        src = np.zeros_like(m)
        if dx >= 0:
            if dx < w:
                src[:, dx:] = m[:, : w - dx]
        else:
            if -dx < w:
                src[:, : w + dx] = m[:, -dx:]
    out = np.zeros_like(m)
    if dy >= 0:
        if dy < h:
            out[dy:, :] = src[: h - dy, :]
    else:
        if -dy < h:
            out[: h + dy, :] = src[-dy:, :]
    return out


def seam_weight_map(dirs: np.ndarray, adapter: Any) -> np.ndarray:
    """Per-pixel loss weight emphasizing spherical domain seams/edges."""
    lon, lat = angles_from_dirs(dirs)
    lat_edge = np.maximum(0.0, adapter.lat_span / 2.0 - np.abs(lat))
    if adapter.wrap_lon:
        lon_edge = np.maximum(0.0, np.pi - np.abs(lon))
    else:
        lon_edge = np.maximum(0.0, adapter.lon_span / 2.0 - np.abs(lon))
    edge = np.minimum(lat_edge, lon_edge)
    return 1.0 + 2.0 * np.exp(-edge / 0.15)


def solid_angle_pixel_areas(dirs: np.ndarray, adapter: Any) -> np.ndarray:
    """Per-pixel solid angle estimate (steradians) for an ERP carrier.

    ``dΩ = cos(lat) dlon dlat``.  Values are exact up to the local pixel
    footprint and are intentionally zero outside the adapter's spherical
    domain, so masks/metrics never weight nonexistent directions.
    """
    d = np.asarray(dirs, dtype=np.float64)
    h, w = d.shape[:2]
    valid = adapter.in_domain(d)
    _lon, lat = angles_from_dirs(d)
    dlon = adapter.lon_span / max(float(w), 1.0)
    dlat = adapter.lat_span / max(float(h), 1.0)
    area = np.maximum(np.cos(lat), 1e-4) * dlon * dlat
    return np.where(valid, area, 0.0)


def spherical_area_weight_map(dirs: np.ndarray, adapter: Any, min_weight: float = 0.05) -> np.ndarray:
    """Area weight map normalised to mean 1 inside the valid spherical domain."""
    area = solid_angle_pixel_areas(dirs, adapter)
    valid = adapter.in_domain(dirs)
    if not np.any(valid):
        return np.zeros_like(area, dtype=np.float64)
    # cos(lat) weighting; floor avoids exact pole singularity while preserving
    # the equal-area behaviour on the sphere.
    w = area / max(float(area[valid].max()), 1e-12)
    w = np.maximum(w, float(min_weight)) * valid.astype(np.float64)
    mean = float(w[valid].mean()) if np.any(valid) else 1.0
    return w / max(mean, 1e-12)


# ---------------------------------------------------------------------------
# Torch helpers for sampling ERP <-> sphere <-> tangent patches
# ---------------------------------------------------------------------------
def normalized_grid_from_dirs(dirs: np.ndarray, adapter: Any) -> np.ndarray:
    """Return (grid[H,W,2], valid[H,W]) with grid in [-1,1] for grid_sample."""
    grid, valid = adapter.normalized_coords(dirs)
    return grid.astype(np.float32), valid


def sample_erp_torch(image: Any, dirs: np.ndarray, adapter: Any, padding_mode: str = "border"):
    """Sample an eye ERP tensor [..., C, H, W] at spherical directions.

    Returns (sampled[..., C, n, m], valid[n,m]) where n,m match dirs shape.
    """
    import torch
    import torch.nn.functional as F

    grid_np, valid = normalized_grid_from_dirs(dirs, adapter)
    squeeze_batch = image.ndim == 3
    if squeeze_batch:
        image_b = image.unsqueeze(0)
    else:
        image_b = image
    grid = torch.as_tensor(grid_np, dtype=image_b.dtype, device=image_b.device)
    grid = grid.unsqueeze(0).expand(image_b.shape[0], -1, -1, -1)
    out = F.grid_sample(image_b, grid, mode="bilinear", padding_mode=padding_mode, align_corners=False)
    if squeeze_batch:
        out = out.squeeze(0)
    return out, torch.as_tensor(valid, device=image_b.device)


def extract_tangent_patch_torch(
    image: Any,
    adapter: Any,
    region: SphericalRegion,
    patch_size: int,
    padding_mode: str = "border",
):
    """Extract a spherical tangent patch and its valid domain mask.

    image: [C,H,W] or [B,C,H,W] tensor for one eye.
    Returns (patch[..., C, P, P], valid[P,P], dirs[P,P,3]).
    """
    dirs = tangent_patch_directions(
        region.center, region.rx, region.ry, patch_size, region.rotation
    )
    patch, valid = sample_erp_torch(image, dirs, adapter, padding_mode=padding_mode)
    return patch, valid, dirs


def patch_uv_torch(dirs_np: np.ndarray, region: SphericalRegion) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return region.patch_uv(dirs_np)


# ---------------------------------------------------------------------------
# Random spherical region helpers
# ---------------------------------------------------------------------------
def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    n = np.linalg.norm(v)
    if n < EPS:
        return np.array([0.0, 0.0, 1.0])
    return v / n


def sample_direction_in_domain(
    rng: np.random.Generator,
    adapter: Any,
    mode: str = "any",
    max_tries: int = 2000,
) -> np.ndarray:
    """Sample a unit direction inside the adapter's spherical domain.

    Uses an exact area-uniform (y = sin(lat)) hemisphere/equirect sampler so
    far regions near the spherical boundary are reliably reachable.
    """
    center = np.array([0.0, 0.0, 1.0])
    lat_half = adapter.lat_span / 2.0
    lon_half = math.pi if adapter.wrap_lon else adapter.lon_span / 2.0
    sin_lat_half = math.sin(min(lat_half, math.pi / 2.0))
    # Adapter spans are already radians; cap near/far angular distances in radians.
    near_limit = min(math.radians(45.0), adapter.lon_span * 0.4)
    far_limit = min(math.radians(55.0), adapter.lat_span * 0.5)
    for _ in range(max_tries):
        lon = float(rng.uniform(-lon_half, lon_half))
        lat = float(math.asin(rng.uniform(-sin_lat_half, sin_lat_half)))
        d = dirs_from_angles(lon, lat)
        if not bool(adapter.in_domain(d[None, :])[0]):
            continue
        dist = float(angular_distance(center, d))
        if mode == "near" and dist > near_limit:
            continue
        if mode == "far" and dist < far_limit:
            continue
        return d
    # deterministic fallback inside domain
    if mode == "far":
        return dirs_from_angles(0.92 * lon_half, 0.0)
    return dirs_from_angles(0.0, 0.0)


def make_random_region(
    rng: np.random.Generator,
    adapter: Any,
    mode: str = "near",
    kind: str | None = None,
    radius_deg: tuple[float, float] | None = None,
) -> SphericalRegion:
    """Create a spherical cap/ellipse/polygon region with near/far sizing."""
    if kind is None:
        kind = str(rng.choice(["cap", "ellipse", "polygon"], p=[0.3, 0.45, 0.25]))
    center = sample_direction_in_domain(rng, adapter, mode=mode)
    if radius_deg is None:
        if mode == "near":
            lo, hi = 9.0, 22.0
        else:
            lo, hi = 3.0, 8.0
    else:
        lo, hi = radius_deg
    rx = math.radians(float(rng.uniform(lo, hi)))
    ry = rx * float(rng.uniform(0.65, 1.0)) if kind != "cap" else rx
    rotation = float(rng.uniform(0.0, math.pi))
    if kind == "polygon":
        n_vertices = int(rng.integers(5, 9))
        angles = np.sort(rng.uniform(0, 2 * math.pi, size=n_vertices))
        rads = rng.uniform(0.65, 1.0, size=n_vertices) * max(rx, ry)
        a = rads * np.cos(angles)
        b = rads * np.sin(angles)
        cr, sr = math.cos(rotation), math.sin(rotation)
        u = a * cr - b * sr
        v = a * sr + b * cr
        verts = dir_from_tangent(u, v, center)
        region = SphericalRegion(
            center=center,
            rx=max(rx, ry),
            ry=min(rx, ry),
            rotation=rotation,
            kind="polygon",
            vertices=verts,
        )
        # Keep polygon within a sensible angular size around its center.
        verts = normalize(verts)
        return SphericalRegion(center=center, rx=float(rx), ry=float(ry), rotation=rotation, kind="polygon", vertices=verts)
    return SphericalRegion(center=center, rx=float(rx), ry=float(ry), rotation=rotation, kind=kind)
