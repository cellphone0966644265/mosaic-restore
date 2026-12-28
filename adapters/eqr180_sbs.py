"""Default adapter: 180-degree SBS Equirectangular (VR180 EQR)."""
from __future__ import annotations

from typing import Any
import numpy as np

from .base import AdapterError, AdapterSpec, SphericalAdapter


class EQR180SBSAdapter(SphericalAdapter):
    """180° equirectangular, side-by-side stereo.

    Each eye is mapped onto a spherical hemisphere: longitude spans
    [-90°, +90°] and latitude spans [-90°, +90°].  Pixels are therefore
    directions on the sphere, never a flat 2-D canvas.
    """

    spec = AdapterSpec(
        name="180-sbs-eqr",
        stereo="sbs",
        projection="equirectangular",
        lon_fov_deg=180.0,
        lat_fov_deg=180.0,
        wrap_lon=False,
        aliases=("180_sbs_eqr", "180-sbs-equirectangular", "180 sbs equirectangular"),
    )
    allow_any_aspect = True

    def split_eyes(self, frame: Any) -> list[Any]:
        shape = getattr(frame, "shape", None)
        if shape is None:
            raise AdapterError("frame has no shape attribute")
        h, eye_w = self.validate_frame_shape(tuple(shape))
        arr = frame
        if isinstance(arr, np.ndarray):
            axis = arr.ndim - 2  # width axis for (..., H, W, C)
            return [
                np.ascontiguousarray(np.take(arr, range(0, eye_w), axis=axis)),
                np.ascontiguousarray(np.take(arr, range(eye_w, 2 * eye_w), axis=axis)),
            ]
        # Torch tensor support
        try:
            import torch

            if isinstance(arr, torch.Tensor):
                return [arr[..., :eye_w, :].contiguous(), arr[..., eye_w:, :].contiguous()]
        except Exception:
            pass
        raise AdapterError(f"Unsupported frame type: {type(frame)!r}")

    def combine_eyes(self, eyes: list[Any]) -> Any:
        if len(eyes) != 2:
            raise AdapterError(f"SBS adapter expects 2 eyes, got {len(eyes)}")
        a, b = eyes
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            if a.shape != b.shape:
                raise AdapterError(f"eye shape mismatch: {a.shape} vs {b.shape}")
            axis = a.ndim - 2
            return np.concatenate([a, b], axis=axis)
        try:
            import torch

            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                return torch.cat([a, b], dim=-2)
        except Exception:
            pass
        raise AdapterError("Unsupported eye type for combine")
