"""
fsd5/expert/expert.py — The "teacher": a planner that cheats, plus the shared follower.

Explanation: docs/06_pure_pursuit.md (driving) and docs/07_dataset_generation.md (labels).

The expert is split into two halves on purpose:

  plan(gt)  -> Plan      PRIVILEGED. Reads the simulator's true lane geometry and
                         produces the ideal waypoints + target speed. This Plan is
                         exactly the LABEL we train the network to predict.

  drive(gt) -> Controls  plan(gt) fed through the ordinary PathFollower.

At test time (Phase 3) we replace plan(gt) with network(camera images) and
keep the same PathFollower. So "the network drives as well as the expert"
reduces to "the network predicts Plans as well as the expert".
"""

from __future__ import annotations

import math

import numpy as np

from fsd5.control.path_follower import PathFollower
from fsd5.core.geometry import world_to_vehicle
from fsd5.core.types import Controls, Plan, PlanSpec, VehicleProfile
from fsd5.sim.sim_vehicle import GroundTruth


class GroundTruthExpert:
    def __init__(self, profile: VehicleProfile, plan_spec: PlanSpec | None = None,
                 cruise_speed: float | None = None, a_lat_max: float = 3.0):
        """
        cruise_speed: optional cap BELOW the speed limit (m/s). None = drive at the
                      posted limit wherever the bends allow (the normal setting).
        a_lat_max:    comfortable sideways acceleration (m/s^2), sets bend speeds.
        """
        self.p = profile
        self.spec = plan_spec or PlanSpec.for_profile(profile)
        self.cruise = cruise_speed if cruise_speed is not None else profile.max_speed
        self.a_lat_max = a_lat_max
        self.follower = PathFollower(profile)
        self.last_plan: Plan | None = None

    # ------------------------------------------------------------------ plan
    def waypoints(self, gt: GroundTruth) -> np.ndarray:
        """
        Lane-centre points k*spacing metres down the road (k = 1..n), in the vehicle frame.

        1. gt.s is how far along the road the car is (Frenet s of the rear axle).
        2. For each k, sample the road centre and its left-normal at s + k*spacing.
        3. Shift right by half a lane to get the right lane's centre.
        4. Express in the vehicle frame (doc 01).
        Note: the points depend on WHERE the car is on the road but not on where it
        is pointing or how far it has drifted. A drifted car still gets labels that
        point back to the lane centre. That is what teaches recovery (doc 07).
        """
        tr, st = gt.track, gt.state
        s = gt.s + self.spec.spacing * np.arange(1, self.spec.n_waypoints + 1)
        pos, nrm = tr.sample(s)
        lane = pos - 0.5 * tr.road.lane_width * nrm
        return world_to_vehicle(lane, st.x, st.y, st.yaw)

    def target_speed(self, gt: GroundTruth) -> float:
        """
        The speed rule:   target = min(speed limit, bend speed, cruise cap)
        Bend speed: the fastest speed such that sideways acceleration v^2*|kappa|
        stays under a_lat_max for the sharpest bend within braking distance
        (v^2 / 2*2 m/s^2) + lookahead.
        """
        tr, v = gt.track, gt.state.v
        preview = v ** 2 / 4.0 + self.follower.lookahead(v)
        n_prev = max(1, int(preview / tr.ds))
        idx = (gt.track_index + np.arange(n_prev)) % tr.n
        k_max = float(np.max(np.abs(tr.curvature[idx])))
        v_bend = math.sqrt(self.a_lat_max / max(k_max, 1e-6))
        return min(gt.speed_limit, v_bend, self.cruise)

    def plan(self, gt: GroundTruth) -> Plan:
        self.last_plan = Plan(waypoints=self.waypoints(gt), target_speed=self.target_speed(gt))
        return self.last_plan

    # ----------------------------------------------------------------- drive
    def drive(self, gt: GroundTruth) -> Controls:
        return self.follower.follow(self.plan(gt), gt.state.v)
