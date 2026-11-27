"""
tests/test_phase1.py — Checks that the math does what the docs claim.

Run from the repo root:   python -m pytest -q

Each test is a small experiment with a known right answer, worked out by hand.
"""

import math

import numpy as np
import pytest

from fsd5.core.geometry import vehicle_to_world, world_to_vehicle, wrap_angle
from fsd5.core.types import FULL_SIZE_SEDAN, RC_1_10, CameraSpec, Controls
from fsd5.control.path_follower import pure_pursuit_steer
from fsd5.expert.expert import GroundTruthExpert
from fsd5.sim.dynamics import BicycleModel, VehicleState
from fsd5.sim.renderer import CameraRenderer
from fsd5.sim.sim_vehicle import SimVehicle
from fsd5.sim.track import generate_track


# ------------------------------------------------------------------ geometry
def test_wrap_angle():
    assert wrap_angle(2 * math.pi + 0.1) == pytest.approx(0.1)
    assert wrap_angle(-math.pi - 0.1) == pytest.approx(math.pi - 0.1)


def test_frame_round_trip():
    pts = np.random.default_rng(0).normal(size=(10, 2)) * 50
    back = vehicle_to_world(world_to_vehicle(pts, 3.0, -2.0, 1.1), 3.0, -2.0, 1.1)
    assert np.allclose(back, pts)


def test_point_ahead_is_positive_x():
    # Car at origin facing +y (yaw 90 deg). A point 5 m north is 5 m AHEAD (x=5, y=0).
    p = world_to_vehicle(np.array([[0.0, 5.0]]), 0.0, 0.0, math.pi / 2)[0]
    assert np.allclose(p, [5.0, 0.0])


# ------------------------------------------------------------------ dynamics
def test_straight_line_no_steer():
    m = BicycleModel(FULL_SIZE_SEDAN)
    s = VehicleState(v=10.0)
    for _ in range(100):                       # 1 second at 100 Hz, throttle holding speed vs drag
        s = m.step(s, Controls(0.0, FULL_SIZE_SEDAN.drag * 10.0 / FULL_SIZE_SEDAN.max_accel), 0.01)
    assert s.y == pytest.approx(0.0, abs=1e-9)
    assert s.x == pytest.approx(10.0, rel=1e-3)


def test_turning_circle_radius():
    """With constant wheel angle delta, the rear axle traces a circle of radius L / tan(delta)."""
    p = FULL_SIZE_SEDAN
    m = BicycleModel(p)
    s = VehicleState(v=5.0)
    pts = []
    for _ in range(3000):                      # 30 s: several full circles
        s = m.step(s, Controls(0.5, p.drag * 5.0 / p.max_accel), 0.01)
        pts.append((s.x, s.y))
    pts = np.array(pts[500:])                  # skip the bit while the servo was still turning
    centre = (pts.max(0) + pts.min(0)) / 2
    r = np.linalg.norm(pts - centre, axis=1)
    expected = p.wheelbase / math.tan(0.5 * p.max_steer)
    assert r.mean() == pytest.approx(expected, rel=0.01)


def test_steering_is_rate_limited():
    p = FULL_SIZE_SEDAN
    s = BicycleModel(p).step(VehicleState(), Controls(1.0, 0.0), 0.01)
    assert s.delta == pytest.approx(p.max_steer_rate * 0.01)


# -------------------------------------------------------------------- camera
def test_centre_pixel_ray_matches_pitch():
    """The optical axis (centre pixel) should point forward and down by exactly pitch_deg."""
    cam = CameraSpec(width=161, height=121, pitch_deg=10.0)   # odd sizes => a true centre pixel
    r = CameraRenderer(cam, supersample=1)
    d = r.d_veh[60 * 161 + 80]
    d = d / np.linalg.norm(d)
    p = math.radians(10.0)
    assert np.allclose(d, [math.cos(p), 0.0, -math.sin(p)])


def test_left_of_image_looks_left():
    cam = CameraSpec()
    r = CameraRenderer(cam, supersample=1)
    assert r.d_veh[0, 1] > 0        # top-left pixel's ray has +y (left) component
    assert r.d_veh[cam.width - 1, 1] < 0


# --------------------------------------------------------------------- track
@pytest.mark.parametrize("scale", [1.0, 0.1])
def test_track_is_uniform_closed_and_drivable(scale):
    tr = generate_track(np.random.default_rng(4), scale=scale)
    gaps = np.linalg.norm(np.diff(np.vstack([tr.centerline, tr.centerline[:1]]), axis=0), axis=1)
    assert gaps.max() / gaps.min() < 1.05                 # evenly spaced, including the closing gap
    assert np.max(np.abs(tr.curvature)) < 1 / (18.0 * scale)


def test_frenet_of_lane_point():
    tr = generate_track(np.random.default_rng(1))
    i = 123
    p = tr.centerline[i] - 1.8 * tr.normal[i]             # 1.8 m to the right of the centre
    s, d, idx = tr.frenet(p)
    assert idx == i
    assert d == pytest.approx(-1.8, abs=1e-6)
    assert s == pytest.approx(i * tr.ds, abs=1e-6)


# ------------------------------------------------------------- pure pursuit
def test_pure_pursuit_straight_ahead_is_zero():
    assert pure_pursuit_steer(np.array([10.0, 0.0]), FULL_SIZE_SEDAN) == 0.0


def test_pure_pursuit_target_on_left_steers_left():
    assert pure_pursuit_steer(np.array([10.0, 2.0]), FULL_SIZE_SEDAN) > 0.0


@pytest.mark.parametrize("profile", [FULL_SIZE_SEDAN, RC_1_10])
def test_expert_completes_lap_in_lane(profile):
    sim = SimVehicle(profile, seed=2, supersample=1, map_name="suburban")   # shortest loops: fast test
    sim.reset()
    expert = GroundTruthExpert(profile)
    lane_w = sim.track.road.lane_width
    travelled, last = 0.0, None
    for _ in range(5000):
        gt = sim.ground_truth()
        if last is not None:
            ds = (gt.s - last) % sim.track.length
            travelled += ds if ds < sim.track.length / 2 else 0.0
        last = gt.s
        if travelled > sim.track.length:
            break
        # Must stay within 25% of a lane width of the lane centre at all times.
        assert abs(gt.d + 0.5 * lane_w) < 0.25 * lane_w
        sim.act(expert.drive(gt))
    assert travelled > sim.track.length
