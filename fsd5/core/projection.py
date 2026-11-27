"""
fsd5/core/projection.py — Camera geometry: pixels <-> 3D directions <-> vehicle-frame points.

Derivations: docs/05_camera_and_rendering.md, sections 1-2.

This lives in core/ (not sim/) because a REAL camera obeys the same pinhole
math. The simulator uses it to render; the dataset inspector uses it to
draw labels on images; a real RC car will use it with calibrated numbers.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import rot_y
from .types import CameraSpec

# Camera axes (OpenCV convention): x right, y DOWN, z forward (out of the lens).
# Vehicle axes:                    x forward, y left, z up.
# This matrix's COLUMNS are the camera's x, y, z axes written in vehicle axes:
#   camera x (right)   = vehicle -y  -> ( 0, -1,  0)
#   camera y (down)    = vehicle -z  -> ( 0,  0, -1)
#   camera z (forward) = vehicle +x  -> ( 1,  0,  0)
CAM_TO_VEHICLE_AXES = np.array([[0.0, 0.0, 1.0],
                                [-1.0, 0.0, 0.0],
                                [0.0, -1.0, 0.0]])


def cam_to_vehicle_rotation(cam: CameraSpec) -> np.ndarray:
    """
    3x3 matrix R such that  d_vehicle = R @ d_camera.
    First relabel the axes, then tilt the camera down by its pitch.
    """
    return rot_y(math.radians(cam.pitch_deg)) @ CAM_TO_VEHICLE_AXES


def mount_position(cam: CameraSpec) -> np.ndarray:
    """Lens position in the vehicle frame (metres)."""
    return np.array([cam.mount_x, cam.mount_y, cam.mount_z])


def pixel_rays_vehicle(cam: CameraSpec, supersample: int = 1) -> np.ndarray:
    """
    Direction (in VEHICLE axes, not normalized) that every (sub-)pixel looks along.
    Returns shape (height*ss * width*ss, 3), row-major: row 0 of the image first.

    Pinhole model run backwards: pixel (u, v) looks along ((u-cx)/fx, (v-cy)/fy, 1)
    in camera axes. We use sub-pixel CENTRES: pixel 0 spans [0, 1), so its
    centre is 0.5; with ss=2 its two samples are at 0.25 and 0.75.
    """
    ss = supersample
    u = (np.arange(cam.width * ss) + 0.5) / ss
    v = (np.arange(cam.height * ss) + 0.5) / ss
    uu, vv = np.meshgrid(u, v)                          # (H*ss, W*ss) each
    d_cam = np.stack([(uu - cam.cx) / cam.fx,
                      (vv - cam.cy) / cam.fy,
                      np.ones_like(uu)], axis=-1).reshape(-1, 3)
    return d_cam @ cam_to_vehicle_rotation(cam).T       # row-vector form of R @ d


def project_vehicle_points(cam: CameraSpec, pts_vehicle: np.ndarray):
    """
    The forward direction: where do 3D points (vehicle frame) appear in the image?

    pts_vehicle: (N, 3) points, or (N, 2) ground points (z = 0 is assumed).
    Returns (uv, visible):
      uv:      (N, 2) pixel coordinates (column u, row v), floats.
      visible: (N,) bool, True if the point is in front of the lens AND inside the image.

    Steps:
      1. shift so the lens is the origin:        p - mount
      2. rotate vehicle axes -> camera axes:     R^T (p - mount)   (R^T undoes R)
      3. pinhole projection:                     u = fx X/Z + cx,  v = fy Y/Z + cy
    """
    p = np.asarray(pts_vehicle, dtype=float)
    if p.shape[1] == 2:
        p = np.hstack([p, np.zeros((len(p), 1))])
    R = cam_to_vehicle_rotation(cam)
    pc = (p - mount_position(cam)) @ R                  # row form of R^T @ (p - m)
    Z = pc[:, 2]
    in_front = Z > 1e-6
    Zs = np.where(in_front, Z, 1.0)                     # avoid dividing by zero for points behind
    u = cam.fx * pc[:, 0] / Zs + cam.cx
    v = cam.fy * pc[:, 1] / Zs + cam.cy
    visible = in_front & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    return np.stack([u, v], axis=1), visible
