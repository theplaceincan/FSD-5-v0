"""
tests/test_phase2.py — Checks for the dataset pipeline (docs/07_dataset_generation.md)
and the shared camera projection / path follower it relies on.

Run from the repo root:   python -m pytest -q
"""

import math

import numpy as np
import pytest

from fsd5.control.path_follower import point_along_path
from fsd5.core.projection import pixel_rays_vehicle, project_vehicle_points
from fsd5.core.types import FULL_SIZE_SEDAN, RC_1_10, CameraSpec, PlanSpec
from fsd5.data.dataset_io import list_episodes, load_episode
from fsd5.data.noise import SteeringNoise
from fsd5.data.recorder import (GenConfig, driver_choices, episode_seeds, record_episode,
                                save_episode)
from fsd5.expert.expert import GroundTruthExpert
from fsd5.sim.sim_vehicle import SimVehicle
from fsd5.sim.track import generate_track


# ---------------------------------------------------------------- projection
def test_projection_inverts_pixel_rays():
    """Cast a pixel's ray to the ground, project the hit point back: we must land on that pixel."""
    cam = CameraSpec()
    rays = pixel_rays_vehicle(cam)
    m = np.array([cam.mount_x, cam.mount_y, cam.mount_z])
    for v, u in [(100, 10), (119, 159), (70, 80), (60, 3)]:
        d = rays[v * cam.width + u]
        t = -m[2] / d[2]                                  # ground hit (doc 05, section 3)
        hit = m + t * d
        uv, vis = project_vehicle_points(cam, hit[None, :2])
        assert vis[0]
        assert np.allclose(uv[0], [u + 0.5, v + 0.5])     # pixel centre


def test_points_behind_camera_are_invisible():
    _, vis = project_vehicle_points(CameraSpec(), np.array([[-5.0, 0.0]]))
    assert not vis[0]


# ------------------------------------------------------------- path follower
def test_point_along_path_interpolates():
    wps = np.array([[2.0, 0.0], [4.0, 0.0], [4.0, 2.0]])
    assert np.allclose(point_along_path(wps, 1.0), [1.0, 0.0])
    assert np.allclose(point_along_path(wps, 5.0), [4.0, 1.0])     # 4 m along x, then 1 m up
    assert np.allclose(point_along_path(wps, 99.0), [4.0, 2.0])    # beyond the end: last point


# --------------------------------------------------------------------- track
def test_both_directions_occur():
    rng = np.random.default_rng(0)
    signs = [np.sign(np.sum(generate_track(rng).curvature)) for _ in range(20)]
    assert 1.0 in signs and -1.0 in signs       # total curvature +2pi = CCW loop, -2pi = CW loop


# ------------------------------------------------------------------- labels
def test_waypoints_are_on_lane_centre_ahead():
    sim = SimVehicle(FULL_SIZE_SEDAN, seed=3, supersample=1, map_name="rural")
    sim.reset()
    expert = GroundTruthExpert(FULL_SIZE_SEDAN)
    wp = expert.plan(sim.ground_truth()).waypoints
    spec = PlanSpec.for_profile(FULL_SIZE_SEDAN)
    assert wp.shape == (8, 2)
    # Car starts on the lane centre, aligned: points are roughly k*spacing ahead, close to y = 0.
    assert np.allclose(wp[:, 0], spec.spacing * np.arange(1, 9), rtol=0.05)
    assert np.all(np.abs(wp[:, 1]) < 0.5 * sim.track.road.lane_width)


def test_drifted_car_gets_labels_pointing_back():
    """A car 1 m left of its lane centre should see the lane centre ~1 m to its RIGHT."""
    sim = SimVehicle(FULL_SIZE_SEDAN, seed=3, supersample=1, map_name="rural")
    sim.reset()
    sim.reset(new_track=False, lateral_offset=1.0)
    wp = GroundTruthExpert(FULL_SIZE_SEDAN).plan(sim.ground_truth()).waypoints
    assert wp[0, 1] == pytest.approx(-1.0, abs=0.2)


# ---------------------------------------------------------------------- noise
def test_noise_is_smooth_bounded_and_returns_to_zero():
    noise = SteeringNoise(np.random.default_rng(0), dt=0.05, rate_hz=1.0, amplitude=0.4)
    x = np.array([noise.step() for _ in range(4000)])
    assert np.abs(x).max() <= 0.4
    assert np.abs(np.diff(x)).max() < 0.4 * 2 * 0.05 / 0.4 + 1e-9   # slope of the shortest triangle
    assert 0.0 in x                                                  # there are quiet periods


def test_zero_amplitude_means_no_noise():
    noise = SteeringNoise(np.random.default_rng(0), dt=0.05, amplitude=0.0)
    assert all(noise.step() == 0.0 for _ in range(500))


# -------------------------------------------------------------------- recorder
@pytest.mark.parametrize("profile", ["full_size_sedan", "rc_1_10"])
def test_record_save_load_round_trip(tmp_path, profile):
    cfg = GenConfig(profile=profile, frames_per_episode=30, maps=("suburban",))
    data = record_episode(cfg, episode=0)
    T = len(data["speed"])
    cam = (FULL_SIZE_SEDAN if profile == "full_size_sedan" else RC_1_10).camera
    assert data["images"].shape == (T, cam.height, cam.width, 3)
    assert data["images"].dtype == np.uint8
    assert data["waypoints"].shape == (T, 8, 2)
    assert str(data["map"]) == "suburban"
    assert np.all(data["target_speed"] <= data["speed_limit"] + 1e-6)   # the expert obeys the limit
    save_episode(str(tmp_path), 0, data)
    back = load_episode(list_episodes(str(tmp_path))[0])
    for k in data:
        assert np.array_equal(back[k], data[k])


def test_episodes_are_reproducible():
    cfg = GenConfig(frames_per_episode=10, maps=("suburban",))
    a, b = record_episode(cfg, 5), record_episode(cfg, 5)
    assert np.array_equal(a["images"], b["images"])
    assert episode_seeds(0, 5) != episode_seeds(0, 6)
    sim_seed, drive_seed = episode_seeds(0, 5)
    assert sim_seed != drive_seed                  # the two generators must not share a stream


def test_noisy_fraction_matches_config():
    """Regression test for the shared-seed bug: ~80% of episodes should be noisy."""
    cfg = GenConfig()
    noisy = [driver_choices(cfg, np.random.default_rng(episode_seeds(0, e)[1]))
             for e in range(2000)]
    assert np.mean(noisy) == pytest.approx(1 - cfg.noise_free_fraction, abs=0.03)
