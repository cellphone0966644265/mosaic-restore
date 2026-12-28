"""Spherical projection adapter interfaces.

All adapters split stereo frames into eyes and expose the exact mapping between
pixel coordinates and unit direction vectors on the sphere.  No downstream
module is allowed to invent its own 2-D projection.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Any

import numpy as np


class AdapterError(ValueError):
    """Raised when a frame or metadata is not valid for an adapter."""


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    stereo: str                 # "sbs" or "mono"
    projection: str             # "equirectangular"
    lon_fov_deg: float
    lat_fov_deg: float
    wrap_lon: bool
    aliases: tuple[str, ...] = ()


def _as_numpy(x: Any) -> np.ndarray:
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


class SphericalAdapter(ABC):
    """Base class for projection/stereo adapters."""

    spec: AdapterSpec

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def eye_count(self) -> int:
        return 2 if self.spec.stereo == "sbs" else 1

    @property
    def lon_span(self) -> float:
        return math.radians(self.spec.lon_fov_deg)

    @property
    def lat_span(self) -> float:
        return math.radians(self.spec.lat_fov_deg)

    @property
    def wrap_lon(self) -> bool:
        return self.spec.wrap_lon

    @abstractmethod
    def split_eyes(self, frame: Any) -> list[Any]:
        """Split frame(s) shaped (..., H, W, C) into per-eye views."""

    @abstractmethod
    def combine_eyes(self, eyes: list[Any]) -> Any:
        """Inverse of split_eyes."""

    def validate_frame_shape(self, shape: tuple[int, ...] | list[int]) -> tuple[int, int]:
        """Validate (..., H, W, C) shape and return (eye_h, eye_w)."""
        if len(shape) < 3:
            raise AdapterError(f"Expected image with at least H,W,C dims, got {shape}")
        h, w = int(shape[-3]), int(shape[-2])
        if h <= 0 or w <= 0:
            raise AdapterError(f"Invalid frame size: {h}x{w}")
        eye_w = w // self.eye_count
        if self.eye_count == 2:
            if w % 2 != 0:
                raise AdapterError(f"SBS frame width must be even, got {w}")
            if w != 2 * h and not getattr(self, "allow_any_aspect", True):
                raise AdapterError(f"SBS 180 EQR expects square per-eye frames, got {h}x{w}")
        return h, eye_w

    def directions(self, height: int, width: int, dtype=np.float32) -> np.ndarray:
        """Unit direction vectors for every pixel of one eye (H, W, 3).

        Convention: lon/lat are in radians; lon=0,lat=0 points along +Z.
        Equirectangular pixel centres span [-lon_span/2, +lon_span/2] and
        [-lat_span/2, +lat_span/2].
        """
        if height <= 0 or width <= 0:
            raise AdapterError("height and width must be positive")
        lon = ((np.arange(width, dtype=np.float64) + 0.5) / width - 0.5) * self.lon_span
        lat = (0.5 - (np.arange(height, dtype=np.float64) + 0.5) / height) * self.lat_span
        lon_g, lat_g = np.meshgrid(lon, lat)
        cos_lat = np.cos(lat_g)
        dirs = np.stack(
            [cos_lat * np.sin(lon_g), np.sin(lat_g), cos_lat * np.cos(lon_g)], axis=-1
        )
        return dirs.astype(dtype)

    def angles(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (lon, lat) radians for pixel centres."""
        lon = ((np.arange(width, dtype=np.float64) + 0.5) / width - 0.5) * self.lon_span
        lat = (0.5 - (np.arange(height, dtype=np.float64) + 0.5) / height) * self.lat_span
        lon_g, lat_g = np.meshgrid(lon, lat)
        return lon_g, lat_g

    def in_domain(self, dirs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Whether directions fall inside the valid spherical domain."""
        dirs = np.asarray(dirs, dtype=np.float64)
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        lat = np.arcsin(np.clip(y, -1.0, 1.0))
        lon = np.arctan2(x, z)
        lat_ok = np.abs(lat) <= self.lat_span / 2 + eps
        if self.wrap_lon:
            lon_rel = _wrap(np.array(lon))
            lon_ok = np.abs(lon_rel) <= self.lon_span / 2 + eps  # full 2pi always true
        else:
            lon_ok = np.abs(lon) <= self.lon_span / 2 + eps
        return lat_ok & lon_ok

    def normalized_coords(self, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map directions to normalized [-1, 1] grid coords for ERP events.

        Returns (grid[..., 2], valid_mask, pixel_margin_mask).
        grid order is (gx, gy) suitable for normalised sampling.
        """
        dirs = np.asarray(dirs, dtype=np.float64)
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        lat = np.arcsin(np.clip(y, -1.0, 1.0))
        lon = np.arctan2(x, z)
        if self.wrap_lon:
            lon = 2.0 * np.arcsin(np.clip(np.sin(lon / 2.0), -1.0, 1.0))
        valid = self.in_domain(dirs)
        gx = 2.0 * lon / self.lon_span
        gy = -2.0 * lat / self.lat_span
        gx = np.clip(gx, -1.0, 1.0)
        gy = np.clip(gy, -1.0, 1.0)
        return np.stack([gx, gy], axis=-1), valid

    def validate_metadata(self, meta: dict[str, Any]) -> list[str]:
        """Return a list of human-readable format errors (empty if valid)."""
        errors: list[str] = []
        fmt = str(meta.get("format", "")).strip().lower().replace("°", "")
        accepted = {self.spec.name.lower(), *(a.lower() for a in self.spec.aliases)}
        if fmt not in accepted:
            errors.append(
                f"format mismatch: metadata has {meta.get('format')!r}, adapter expects {self.spec.name!r}"
            )
        stereo = meta.get("stereo")
        if stereo is not None and str(stereo).lower() != self.spec.stereo:
            errors.append(f"stereo mismatch: {stereo!r} != {self.spec.stereo!r}")
        projection = meta.get("projection")
        if projection is not None and str(projection).lower() not in {
            "equirectangular",
            "eqr",
            "equirect",
        }:
            errors.append(f"projection mismatch: {projection!r} is not equirectangular")
        for key, expected in (("fov_lon_deg", self.spec.lon_fov_deg), ("fov_lat_deg", self.spec.lat_fov_deg)):
            if key in meta and abs(float(meta[key]) - expected) > 0.5:
                errors.append(f"{key} mismatch: {meta[key]} != {expected}")
        if "width" in meta or "height" in meta:
            try:
                w, h = int(meta["width"]), int(meta["height"])
                if w <= 0 or h <= 0:
                    errors.append("invalid width/height in metadata")
                else:
                    self.validate_frame_shape((h, w, 3))
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"invalid width/height metadata: {exc}")
        return errors

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "name": self.spec.name,
            "stereo": self.spec.stereo,
            "projection": self.spec.projection,
            "lon_fov_deg": self.spec.lon_fov_deg,
            "lat_fov_deg": self.spec.lat_fov_deg,
            "wrap_lon": self.spec.wrap_lon,
            "eye_count": self.eye_count,
        }


def _wrap(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2 * np.pi) - np.pi
