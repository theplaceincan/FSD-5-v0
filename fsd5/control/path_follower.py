"""
fsd5/control/path_follower.py — Turn a Plan (path + speed) into Controls.

Derivations: docs/06_pure_pursuit.md.

This is the bottom box of the FSD-5 brain (docs/00_architecture.md):

    Plan (waypoints in metres, target speed)  ──►  PathFollower  ──►  Controls (-1..+1)

It is shared by:
  - the ground-truth expert  (Phases 1-2), whose Plan comes from the true lane,
  - the FSD-5 network         (Phase 3+),  whose Plan comes from the camera.
Because both go through this exact code, the network only has to learn to
produce good Plans; it never has to learn steering for a particular car.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fsd5.core.types import Controls, Plan, VehicleProfile


def pure_pursuit_steer(target_xy_vehicle: np.ndarray, profile: VehicleProfile) -> float:
    """
    Steer along the circular arc from the rear axle (pointing along +x) to the target.
      curvature kappa = 2*y / (x^2 + y^2)
      wheel angle delta = atan(L * kappa)
    Returns normalized steer in [-1, 1].
    """
    x, y = float(target_xy_vehicle[0]), float(target_xy_vehicle[1])
    ld2 = x * x + y * y                         # squared distance to the target
    if ld2 < 1e-9:
        return 0.0
    kappa = 2.0 * y / ld2
    delta = math.atan(profile.wheelbase * kappa)
    return float(np.clip(delta / profile.max_steer, -1.0, 1.0))


def speed_to_throttle(v_target: float, v: float, profile: VehicleProfile,
                      gain: float = 2.0) -> float:
    """
    a_desired = gain * (v_target - v)  +  drag * v     (P-control + drag feed-forward)
    throttle  = a / max_accel  (a >= 0)   or   a / max_brake  (a < 0)
    """
    a = gain * (v_target - v) + profile.drag * v
    t = a / profile.max_accel if a >= 0 else a / profile.max_brake
    return float(np.clip(t, -1.0, 1.0))


def point_along_path(waypoints: np.ndarray, distance: float) -> np.ndarray:
    """
    Walk `distance` metres along the polyline  origin -> wp[0] -> wp[1] -> ...
    and return the point you end up at (linear interpolation inside a segment).
    If the path is shorter than `distance`, return its last point.

    The polyline starts at the rear axle (0, 0) because the car is there now.
    """
    pts = np.vstack([np.zeros((1, 2)), np.asarray(waypoints, dtype=float)])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)       # length of each segment
    cum = np.concatenate([[0.0], np.cumsum(seg)])            # distance at each vertex
    if distance >= cum[-1]:
        return pts[-1].copy()
    k = int(np.searchsorted(cum, distance, side="right")) - 1   # segment that contains `distance`
    f = (distance - cum[k]) / max(seg[k], 1e-9)                  # fraction along that segment
    return pts[k] + f * (pts[k + 1] - pts[k])


@dataclass
class FollowerDebug:
    """What the follower was aiming at this frame (for visualisation)."""
    target_vehicle: np.ndarray
    lookahead: float


class PathFollower:
    def __init__(self, profile: VehicleProfile, lookahead_gain: float = 0.25,
                 lookahead_min_wheelbases: float = 1.75):
        """
        Lookahead Ld = Ld_min + lookahead_gain * speed.
          Ld_min is in wheelbases so it scales with the car's size.
          Too small -> weaving; too large -> cutting corners. See docs/06.
        """
        self.p = profile
        self.k_ld = lookahead_gain
        self.ld_min = lookahead_min_wheelbases * profile.wheelbase
        self.debug: FollowerDebug | None = None

    def lookahead(self, speed: float) -> float:
        return self.ld_min + self.k_ld * speed

    def follow(self, plan: Plan, speed: float) -> Controls:
        ld = self.lookahead(speed)
        target = point_along_path(plan.waypoints, ld)
        steer = pure_pursuit_steer(target, self.p)
        throttle = speed_to_throttle(plan.target_speed, speed, self.p)
        self.debug = FollowerDebug(target_vehicle=target, lookahead=ld)
        return Controls(steer=steer, throttle=throttle)
