"""
tests/test_maps.py — Checks for map themes, city-block tracks, 3D objects and speed limits
(docs/11_maps.md).

Run from the repo root:   python -m pytest -q
"""

import math

import numpy as np
import pytest

from fsd5.core.types import FULL_SIZE_SEDAN, RC_1_10, Controls
from fsd5.expert.expert import GroundTruthExpert
from fsd5.sim import track as T
from fsd5.sim.maps import MPH, THEMES, build_world
from fsd5.sim.objects import Scene, car_boxes, make_boxes, ray_box, ray_sphere
from fsd5.sim.renderer import CameraRenderer, RenderStyle
from fsd5.sim.sim_vehicle import SimVehicle


# ------------------------------------------------------------ city blocks
def test_outline_of_an_L_shape():
    #  X .
    #  X X        3 cells -> an L with 6 corners, counter-clockwise
    cells = {(0, 0), (1, 0), (0, 1)}
    corners = T._outline(cells)
    assert len(corners) == 6
    xy = np.array(corners, float)
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    assert area == pytest.approx(3.0)           # shoelace formula: +3 = counter-clockwise, 3 cells


def test_diagonal_touch_is_rejected():
    assert T._touches_diagonally({(0, 0), (1, 1)})
    assert T._touches_diagonally({(1, 0), (0, 1)})
    assert not T._touches_diagonally({(0, 0), (1, 0), (1, 1)})


def test_fill_holes():
    ring = {(x, y) for x in range(3) for y in range(3)} - {(1, 1)}
    assert (1, 1) in T._fill_holes(ring)


def test_grid_track_corners_have_the_requested_radius():
    tr = T.generate_grid_track(np.random.default_rng(0), corner_radius=12.0)
    k = np.abs(tr.curvature)
    assert k.max() == pytest.approx(1 / 12.0, rel=0.03)    # corners: exactly the arc radius
    assert np.mean(k < 1e-3) > 0.5                          # most of the loop is straight street


# ------------------------------------------------------------ ray tests
def test_ray_hits_box_front_face():
    o = np.array([0.0, 0.0, 1.0])
    d = np.array([[1.0, 0.0, 0.0]])                          # straight along +x
    t, n, local, axis = ray_box(o, d, center=(10.0, 0.0), yaw=0.0, half=(2.0, 3.0), z0=0.0, height=5.0)
    assert t[0] == pytest.approx(8.0)                        # front face at x = 10 - 2
    assert np.allclose(n[0], [-1, 0, 0])                     # facing back at the ray


def test_ray_misses_box_and_rotated_box():
    o = np.array([0.0, 0.0, 1.0])
    d = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    t, *_ = ray_box(o, d, center=(10.0, 5.0), yaw=0.0, half=(2.0, 3.0), z0=0.0, height=5.0)
    assert np.isinf(t).all()                                  # box is off to the side
    # Rotate a long thin box 90 degrees so it now blocks the ray.
    t, *_ = ray_box(o, d[:1], center=(10.0, 0.0), yaw=math.pi / 2, half=(4.0, 0.5), z0=0.0, height=5.0)
    assert t[0] == pytest.approx(9.5)


def test_ray_sphere():
    o = np.zeros(3)
    t, n = ray_sphere(o, np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]), np.array([0.0, 0.0, 10.0]), 2.0)
    assert t[0] == pytest.approx(8.0) and np.allclose(n[0], [0, 0, -1])
    assert np.isinf(t[1])


def test_fast_object_rendering_matches_brute_force():
    """Rendering only the on-screen rectangle of each box must give the SAME image as testing every ray."""
    rng = np.random.default_rng(0)
    world = build_world(THEMES["city"], rng, 1.0, 1.0, 30.0)
    r = CameraRenderer(FULL_SIZE_SEDAN.camera, supersample=1)
    tr = world.track
    x, y = tr.lane_center()[50]
    yaw = tr.heading[50]
    style = RenderStyle.default()
    fast = r.render(world.texture, style, x, y, yaw, scene=world.scene)
    r._box_rects = lambda b, idx, o, R: [(i, (0, r.Hs, 0, r.Ws)) for i in idx]   # every ray, every box
    slow = r.render(world.texture, style, x, y, yaw, scene=world.scene)
    assert np.array_equal(fast, slow)
    assert len(world.scene.boxes) > 0


def test_box_in_view_changes_the_image():
    r = CameraRenderer(FULL_SIZE_SEDAN.camera, supersample=1)
    world = build_world(THEMES["rural"], np.random.default_rng(0), 1.0, 1.0, 30.0)
    tr = world.track
    x, y = tr.lane_center()[0]
    yaw = tr.heading[0]
    style = RenderStyle.default()
    empty = r.render(world.texture, style, x, y, yaw)
    car = car_boxes(4.7, 1.85, 1.0, x + 15 * math.cos(yaw), y + 15 * math.sin(yaw), yaw)
    with_car = r.render(world.texture, style, x, y, yaw, scene=Scene().with_boxes(car))
    changed = np.abs(with_car.astype(int) - empty).sum(axis=2) > 30
    # Expected size from the pinhole model: the car's rear is ~13.4 m from the lens, so
    # 1.85 m wide -> 80 * 1.85 / 13.4 ~ 11 px across, and roughly 8 px tall.
    rows, cols = np.nonzero(changed)
    assert 50 < changed.sum() < 200
    assert abs(cols.mean() - 80) < 3                         # straight ahead: centred
    assert 6 <= cols.max() - cols.min() + 1 <= 14


# ------------------------------------------------------------ worlds
@pytest.mark.parametrize("name", ["city", "suburban", "rural"])
def test_objects_never_stand_on_the_road(name):
    world = build_world(THEMES[name], np.random.default_rng(1), 1.0, 1.0, 30.0)
    b = world.scene.boxes
    assert len(b) > 0
    tr = world.track
    for i in range(len(b)):
        pts = np.array([b.center[i]])
        d = np.sqrt(np.min(np.sum((tr.centerline - pts) ** 2, axis=1)))
        assert d > tr.road.half_width + tr.road.shoulder_width     # box centre is off the road


@pytest.mark.parametrize("name", ["city", "suburban", "rural"])
def test_speed_limits(name):
    w = build_world(THEMES[name], np.random.default_rng(2), 1.0, 1.0, 30.0)
    assert w.speed_limit in [v * MPH for v in THEMES[name].speed_limits_mph]
    rc = build_world(THEMES[name], np.random.default_rng(2), 0.1, 0.1, 3.0)
    assert rc.speed_limit <= 3.0                                     # never above an RC car's top speed


@pytest.mark.parametrize("name", ["city", "suburban", "rural"])
def test_expert_obeys_limit_and_lane_on_every_map(name):
    sim = SimVehicle(FULL_SIZE_SEDAN, seed=5, supersample=1, map_name=name)
    sim.reset()
    expert = GroundTruthExpert(FULL_SIZE_SEDAN)
    lane_w = sim.track.road.lane_width
    for _ in range(300):
        gt = sim.ground_truth()
        assert abs(gt.d + 0.5 * lane_w) < 0.2 * lane_w
        assert gt.state.v <= gt.speed_limit + 0.3                    # small overshoot allowed by P-control
        sim.act(expert.drive(gt))
