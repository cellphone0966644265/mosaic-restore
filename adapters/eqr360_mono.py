"""Extension adapter: 360-degree mono equirectangular with longitude wrap."""
from __future__ import annotations

from .base import AdapterSpec
from .eqr180_sbs import EQR180SBSAdapter


class EQR360MonoAdapter(EQR180SBSAdapter):
    """360° mono EQR; latitude wraps? longitude wraps around the sphere."""

    spec = AdapterSpec(
        name="360-mono-eqr",
        stereo="mono",
        projection="equirectangular",
        lon_fov_deg=360.0,
        lat_fov_deg=180.0,
        wrap_lon=True,
        aliases=("360-mono-equirectangular", "360_mono_eqr"),
    )
    allow_any_aspect = True

    def split_eyes(self, frame):
        shape = getattr(frame, "shape", None)
        if shape is None:
            raise ValueError("frame has no shape attribute")
        self.validate_frame_shape(tuple(shape))
        return [frame]

    def combine_eyes(self, eyes):
        if len(eyes) != 1:
            raise ValueError(f"mono adapter expects 1 eye, got {len(eyes)}")
        return eyes[0]
