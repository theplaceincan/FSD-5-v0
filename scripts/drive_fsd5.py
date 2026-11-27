"""
scripts/drive_fsd5.py — Let the trained FSD-5 network drive, and score it.

Usage (from the repo root):
    python scripts/drive_fsd5.py --checkpoint runs/sedan_v2/best.pt              # watch it drive
    python scripts/drive_fsd5.py --checkpoint runs/sedan_v2/best.pt --headless --episodes 20   # exam

The exam (docs/10_closed_loop.md), one episode per map in turn (city, suburban, rural):
  - every episode is a NEW road with a NEW look the network has never seen
    (exam seeds are 1,000,000 + i; dataset episodes use hashed seeds from
    SeedSequence, so the chance of a repeat is about 1 in 4 billion per pair),
  - camera noise is ON,
  - the car starts stopped on the lane centre and drives for --seconds (or one lap),
  - FAIL if the rear axle ever leaves its lane (|lane error| > half a lane),
  - also scored: how fast it chose to go, compared with the posted speed limit.

Colours in the viewer:  green = FSD-5's predicted path,  blue = the expert's path (for
comparison only; FSD-5 never sees it).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fsd5.brain.driver import FSD5Driver
from fsd5.core.types import PROFILES
from fsd5.expert.expert import GroundTruthExpert
from fsd5.sim.maps import MAP_NAMES
from fsd5.sim.sim_vehicle import SimVehicle

EXAM_SEED_BASE = 1_000_000


def run_episode(driver: FSD5Driver, sim: SimVehicle, viewer=None, max_seconds: float = 60.0,
                screenshot: str = "", screenshot_frame: int = 0) -> dict:
    """Drive one lap. Returns metrics. Uses ground truth ONLY to score and to draw."""
    obs = sim.reset(new_track=True)
    driver.reset()
    expert = GroundTruthExpert(sim.profile)                  # reference path for the viewer
    lane_w = sim.track.road.lane_width
    travelled, last_s, errs, frame = 0.0, None, [], 0
    speeds = []
    result = "passed"                                        # drove max_seconds without leaving the lane
    while sim.time < max_seconds:
        gt = sim.ground_truth()
        if last_s is not None:
            ds = (gt.s - last_s) % sim.track.length
            travelled += ds if ds < sim.track.length / 2 else 0.0
        last_s = gt.s
        lane_err = gt.d + 0.5 * lane_w
        errs.append(abs(lane_err))
        speeds.append(obs.speed)
        if abs(lane_err) > 0.5 * lane_w:
            result = "left lane"
            break
        if travelled >= sim.track.length:
            result = "lap complete"
            break

        controls = driver.drive(obs)                         # FSD-5: camera in, controls out
        if viewer is not None:
            plan = driver.last_plan
            ref = expert.plan(gt)
            ok = viewer.draw(obs, None, [
                f"FSD-5 driving ({sim.world.theme.name})  t={sim.time:5.1f}s  lap {100 * travelled / sim.track.length:5.1f}%",
                f"speed {obs.speed:5.2f}  limit {obs.speed_limit:5.2f}  FSD-5 target {plan.target_speed:5.2f}"
                f"  (expert {ref.target_speed:5.2f})",
                f"steer {controls.steer:+.2f}  throttle {controls.throttle:+.2f}",
                f"lane error {lane_err:+.2f} m",
            ], paths=[(ref.waypoints, (60, 140, 255)), (plan.waypoints, (40, 230, 90))])
            if screenshot and frame == screenshot_frame:
                viewer.save(screenshot)
                print("saved", screenshot)
            if not ok:
                result = "quit"
                break
        obs = sim.act(controls)
        frame += 1
    limit = sim.world.speed_limit
    return {"result": result, "map": sim.world.theme.name, "distance_m": travelled,
            "lap_fraction": travelled / sim.track.length,
            "mean_abs_lane_err_m": float(np.mean(errs)), "max_abs_lane_err_m": float(np.max(errs)),
            "seconds": sim.time, "mean_speed_frac": float(np.mean(speeds)) / limit,
            "max_over_limit": max(0.0, float(np.max(speeds)) - limit)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join("runs", "sedan_v2", "best.pt"))
    ap.add_argument("--profile", default="full_size_sedan", choices=sorted(PROFILES))
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--map", default="", choices=["", *MAP_NAMES], help="one map only (default: take turns)")
    ap.add_argument("--seconds", type=float, default=60.0, help="length of each exam drive")
    ap.add_argument("--seed", type=int, default=0, help="exam seed offset (try others for new roads)")
    ap.add_argument("--headless", action="store_true", help="no window; just print the scores")
    ap.add_argument("--screenshot", default="")
    ap.add_argument("--screenshot-frame", type=int, default=100)
    args = ap.parse_args()

    profile = PROFILES[args.profile]
    driver = FSD5Driver(args.checkpoint, profile)
    viewer = None
    results = []
    for e in range(args.episodes):
        map_name = args.map or MAP_NAMES[e % len(MAP_NAMES)]
        sim = SimVehicle(profile, seed=EXAM_SEED_BASE + args.seed + e, sensor_noise=True,
                         map_name=map_name)
        if viewer is None and not args.headless:
            from fsd5.viz.viewer import Viewer
            viewer = Viewer(sim)
        elif viewer is not None:
            viewer.sim = sim
        r = run_episode(driver, sim, viewer, max_seconds=args.seconds, screenshot=args.screenshot,
                        screenshot_frame=args.screenshot_frame)
        results.append(r)
        print(f"episode {e + 1} ({r['map']:8s}): {r['result']:>12}  {r['distance_m']:6.0f} m  "
              f"mean |lane err| {r['mean_abs_lane_err_m']:.2f} m  max {r['max_abs_lane_err_m']:.2f} m  "
              f"speed {100 * r['mean_speed_frac']:3.0f}% of limit", flush=True)
        if r["result"] == "quit":
            break
    if viewer is not None:
        viewer.close()

    done = [r for r in results if r["result"] != "quit"]
    if done:
        print()
        for m in [*MAP_NAMES, None]:
            rs = [r for r in done if m is None or r["map"] == m]
            if not rs:
                continue
            ok = sum(r["result"] != "left lane" for r in rs)
            print(f"EXAM {m or 'ALL':8s}: {ok}/{len(rs)} passed   "
                  f"mean |lane err| {np.mean([r['mean_abs_lane_err_m'] for r in rs]):.2f} m   "
                  f"worst {max(r['max_abs_lane_err_m'] for r in rs):.2f} m   "
                  f"speed {100 * np.mean([r['mean_speed_frac'] for r in rs]):.0f}% of limit   "
                  f"worst over limit {max(r['max_over_limit'] for r in rs):.2f} m/s")


if __name__ == "__main__":
    main()
