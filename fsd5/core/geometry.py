"""
fsd5/core/geometry.py — Small math helpers used everywhere.

All angles are in RADIANS. All rotations are counter-clockwise-positive,
following the right-hand rule (docs/01_coordinate_frames.md).
"""

from __future__ import annotations

import math

import numpy as np


def wrap_angle(a: float) -> float:
    """
    Wrap an angle into (-pi, pi].

    Why: headings like 359 deg and -1 deg are the same direction, but
    subtracting them naively gives 360 deg of "error". Wrapping fixes that.
    The trick: atan2(sin a, cos a) always returns the equivalent angle in (-pi, pi].
    """
    return math.atan2(math.sin(a), math.cos(a))


def rot2d(theta: float) -> np.ndarray:
    """
    2x2 rotation matrix that rotates a vector counter-clockwise by theta.

        [x']   [cos -sin] [x]
        [y'] = [sin  cos] [y]

    Derivation: the unit x-axis (1,0) rotated by theta lands at (cos, sin),
    and the unit y-axis (0,1) lands at (-sin, cos). Those are the columns.
    """
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def rot_z(theta: float) -> np.ndarray:
    """3x3 rotation about the z (up) axis. Same as rot2d, with z left unchanged."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(theta: float) -> np.ndarray:
    """
    3x3 rotation about the y axis, counter-clockwise when looking down +y
    towards the origin. With x forward, y left, z up: a POSITIVE theta tips
    the x-axis DOWN (towards -z). We use this to pitch the camera down.
        x-axis (1,0,0) -> (cos, 0, -sin)
    """
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def world_to_vehicle(points_xy: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """
    Express world points in the vehicle frame (origin at rear axle, x forward, y left).

    points_xy: array (N, 2) of world coordinates.
    Returns:   array (N, 2) of vehicle-frame coordinates.

    Math: p_vehicle = R(-yaw) @ (p_world - car_position).
    First shift so the car is at the origin, then undo the car's rotation.
    We write it as (p - t) @ R(yaw), which is the same as R(yaw)^T @ (p - t)
    for every row at once (R^T = R(-yaw) for rotation matrices).
    """
    d = np.asarray(points_xy, dtype=float) - np.array([x, y])
    return d @ rot2d(yaw)


def vehicle_to_world(points_xy: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """Inverse of world_to_vehicle: p_world = R(yaw) @ p_vehicle + car_position."""
    p = np.asarray(points_xy, dtype=float)
    return p @ rot2d(yaw).T + np.array([x, y])
