"""Spherical tracker on S^2 using geodesic exp/log maps and parallel transport.

All state lives on the unit sphere:
  * position: unit direction `center` in R^3 with |c| = 1
  * velocity: tangent vector `vel` at `center` (rad per frame along great circle)
  * motion model: c_next = exp_map(c, parallel_transport(c, c_pred, vel))
  * association gate: geodesic angular distance (radians) on S^2
  * size: angular radii rx, ry (radians), smoothed with EMA

No 2D image plane coordinates, pixel boxes, or connected components are used.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .spherical import SphericalRegion, angular_distance, normalize


def _unit(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(n, 1e-12)


def _project_tangent(c: np.ndarray, v: np.ndarray) -> np.ndarray:
    c = _unit(c)
    v = np.asarray(v, dtype=np.float64)
    return v - c * np.sum(v * c, axis=-1, keepdims=True)


def exp_map(c: np.ndarray, tangent: np.ndarray, t: float = 1.0) -> np.ndarray:
    """Exponential map on S^2: move from point c along tangent vector `tangent` by factor t."""
    c = _unit(c)
    v = _project_tangent(c, np.asarray(tangent, dtype=np.float64) * float(t))
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    direction = np.where(theta > 1e-12, v / np.maximum(theta, 1e-12), np.zeros_like(v))
    out = c * np.cos(theta) + direction * np.sin(theta)
    return _unit(out)


def log_map(c: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Logarithmic map on S^2: tangent vector at c pointing towards p (angle in radians)."""
    c = _unit(c)
    p = _unit(p)
    cos_t = np.clip(np.sum(c * p, axis=-1, keepdims=True), -1.0, 1.0)
    theta = np.arccos(cos_t)
    v = p - c * cos_t
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    scale = np.where(n > 1e-12, theta / np.maximum(n, 1e-12), 0.0)
    return v * scale


def parallel_transport(c_from: np.ndarray, c_to: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Parallel-transport tangent vector(s) `v` from `c_from` to `c_to` along the geodesic."""
    a = _unit(c_from).reshape(-1, 3)[0]
    b = _unit(c_to).reshape(-1, 3)[0]
    axis = np.cross(a, b)
    sin_t = np.linalg.norm(axis)
    if sin_t < 1e-12:
        # same point (or antipodal): keep tangent at target
        return _project_tangent(b, v)
    axis = axis / sin_t
    theta = math.atan2(sin_t, float(np.dot(a, b)))
    ct, st = math.cos(theta), math.sin(theta)
    vec = np.asarray(v, dtype=np.float64)
    rot = vec * ct + np.cross(axis, vec) * st + axis * np.sum(vec * axis, axis=-1, keepdims=True) * (1.0 - ct)
    return _project_tangent(b, rot)


def slerp_dir(c0: np.ndarray, c1: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic interpolation between two unit directions."""
    a0 = _unit(np.asarray(c0, dtype=np.float64).reshape(3))
    return exp_map(a0, log_map(a0, _unit(np.asarray(c1, dtype=np.float64).reshape(3))), alpha)


def clone_tracks(tracks: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tr in tracks or []:
        cp = dict(tr)
        for k in ("center", "vel", "pred_center"):
            if k in cp and cp[k] is not None:
                cp[k] = np.asarray(cp[k], dtype=np.float64).copy()
        out.append(cp)
    return out


def track_to_region(tr: dict[str, Any]) -> SphericalRegion:
    return SphericalRegion(
        center=_unit(np.asarray(tr["center"], dtype=np.float64).reshape(3)),
        rx=float(max(1e-4, tr.get("rx", 0.03))),
        ry=float(max(1e-4, tr.get("ry", 0.03))),
        rotation=float(tr.get("rotation", 0.0)),
        kind="ellipse",
    )


def s2_track_step(tracks: list[dict[str, Any]], frame_idx: int) -> list[dict[str, Any]]:
    """Predict tracks forward to `frame_idx` using exp_map and parallel-transported velocity."""
    out: list[dict[str, Any]] = []
    for tr in tracks:
        c = _unit(np.asarray(tr["center"], dtype=np.float64).reshape(3))
        vel = _project_tangent(c, np.asarray(tr.get("vel", np.zeros(3)), dtype=np.float64).reshape(3))
        dt = max(0, int(frame_idx) - int(tr.get("last_frame", frame_idx)))
        pred = exp_map(c, vel, float(dt))
        vel_pred = parallel_transport(c, pred, vel)
        d = dict(tr)
        d["center"] = c
        d["vel"] = vel
        d["pred_center"] = pred
        d["pred_vel"] = vel_pred
        out.append(d)
    return out


def s2_track_update(
    tracks: list[dict[str, Any]],
    detections: list[SphericalRegion],
    frame_idx: int,
    *,
    max_match_deg: float = 7.0,
    max_missed_track: int = 3,
    max_missed_mask: int = 1,
    min_hits_carry: int = 2,
) -> tuple[list[dict[str, Any]], list[SphericalRegion], np.ndarray]:
    """Associate detections to tracks on S^2.

    Returns (updated_tracks, regions_for_frame, matched_det_mask).
    - Matched detections update velocity via log_map displacement and parallel transport.
    - New detections create tracks immediately (hits=1) and appear in this frame's regions.
    - Missed tracks stay in state up to `max_missed_track` for re-association, but are only
      emitted in `regions_for_frame` when stable (`hits >= min_hits_carry`) and very recently
      missed (`missed <= max_missed_mask`). This prevents ghost masks when mosaic disappears.
    """
    preds = s2_track_step(tracks, frame_idx)
    n_tr = len(preds)
    n_det = len(detections)
    used_det = np.zeros(n_det, dtype=bool)
    used_tr = np.zeros(n_tr, dtype=bool)

    pairs: list[tuple[float, int, int]] = []
    for ti, tr in enumerate(preds):
        pc = tr["pred_center"].reshape(1, 3)
        for di, det in enumerate(detections):
            dc = np.asarray(det.center, dtype=np.float64).reshape(1, 3)
            ang = math.degrees(float(angular_distance(pc, dc)[0]))
            gate = max(max_match_deg, math.degrees(max(det.rx, det.ry, float(tr.get("rx", det.rx)), float(tr.get("ry", det.ry)))) * 1.8)
            if ang <= gate:
                pairs.append((ang, ti, di))
    pairs.sort(key=lambda item: item[0])

    new_tracks: list[dict[str, Any]] = []
    regions: list[SphericalRegion] = []

    for _, ti, di in pairs:
        if used_tr[ti] or used_det[di]:
            continue
        used_tr[ti] = True
        used_det[di] = True
        tr = preds[ti]
        det = detections[di]
        pc = _unit(np.asarray(tr["pred_center"], dtype=np.float64).reshape(3))
        obs_c = _unit(np.asarray(det.center, dtype=np.float64).reshape(3))
        dt = max(1, int(frame_idx) - int(tr.get("last_frame", frame_idx - 1)))

        # Predicted velocity transported from last observed center to predicted center
        old_c = _unit(np.asarray(tr["center"], dtype=np.float64).reshape(3))
        pred_vel = _project_tangent(pc, parallel_transport(old_c, pc, np.asarray(tr.get("vel", np.zeros(3)), dtype=np.float64)))

        # Observed displacement from prediction to observation (in rad) -> angular velocity
        disp_obs = log_map(pc, obs_c)
        vel_obs = disp_obs / float(dt)
        vel_blend = 0.6 * pred_vel + 0.4 * vel_obs
        # transport velocity to the smoothed center tangent plane
        cur_c = slerp_dir(pc, obs_c, 0.5)
        vel_cur = _project_tangent(cur_c, parallel_transport(pc, cur_c, vel_blend))

        alpha_shape = 0.35
        rx = float((1.0 - alpha_shape) * float(tr.get("rx", det.rx)) + alpha_shape * float(det.rx))
        ry = float((1.0 - alpha_shape) * float(tr.get("ry", det.ry)) + alpha_shape * float(det.ry))
        # rotation angle wrap-aware EMA
        rot_old = float(tr.get("rotation", det.rotation))
        d_rot = (float(det.rotation) - rot_old + math.pi / 2.0) % math.pi - math.pi / 2.0
        rot = rot_old + alpha_shape * d_rot

        nt: dict[str, Any] = {
            "track_id": tr.get("track_id"),
            "center": cur_c,
            "vel": vel_cur,
            "rx": rx,
            "ry": ry,
            "rotation": float(rot),
            "last_frame": int(frame_idx),
            "hits": int(tr.get("hits", 0)) + 1,
            "missed": 0,
            "age": int(tr.get("age", 0)) + 1,
        }
        new_tracks.append(nt)
        # Use detection geometry anchored near tracked center (S^2)
        regions.append(SphericalRegion(center=cur_c, rx=rx, ry=ry, rotation=float(rot), kind="ellipse"))

    # Unmatched detections -> new tracks (emit immediately so we do not miss frame 0)
    next_id = 0
    for tr in tracks:
        tid = tr.get("track_id")
        if isinstance(tid, int) and tid >= next_id:
            next_id = tid + 1
    for tr in new_tracks:
        tid = tr.get("track_id")
        if isinstance(tid, int) and tid >= next_id:
            next_id = tid + 1

    for di, det in enumerate(detections):
        if used_det[di]:
            continue
        c = _unit(np.asarray(det.center, dtype=np.float64).reshape(3))
        nt = {
            "track_id": next_id,
            "center": c,
            "vel": np.zeros(3, dtype=np.float64),
            "rx": float(det.rx),
            "ry": float(det.ry),
            "rotation": float(det.rotation),
            "last_frame": int(frame_idx),
            "hits": 1,
            "missed": 0,
            "age": 1,
        }
        next_id += 1
        new_tracks.append(nt)
        regions.append(SphericalRegion(center=c, rx=float(det.rx), ry=float(det.ry), rotation=float(det.rotation), kind="ellipse"))

    # Unmatched tracks -> keep in state briefly for re-association, emit to mask only if stable & fresh
    for ti, tr in enumerate(preds):
        if used_tr[ti]:
            continue
        missed = int(tr.get("missed", 0)) + 1
        if missed > max_missed_track:
            continue
        pred_c = _unit(np.asarray(tr.get("pred_center", tr["center"]), dtype=np.float64).reshape(3))
        old_c = _unit(np.asarray(tr["center"], dtype=np.float64).reshape(3))
        nt = dict(tr)
        for k in ("pred_center", "pred_vel"):
            nt.pop(k, None)
        nt["center"] = pred_c
        nt["vel"] = _project_tangent(pred_c, parallel_transport(old_c, pred_c, np.asarray(tr.get("vel", np.zeros(3)), dtype=np.float64)))
        nt["last_frame"] = int(frame_idx)
        nt["missed"] = missed
        new_tracks.append(nt)
        if int(nt.get("hits", 0)) >= int(min_hits_carry) and missed <= int(max_missed_mask):
            regions.append(track_to_region(nt))

    return new_tracks, regions, used_det
