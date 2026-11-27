"""
scripts/drive_expert.py — Watch the ground-truth expert drive a random road.

Usage (from the repo root):
    python scripts/drive_expert.py                      # full-size car, live window
    python scripts/drive_expert.py --profile rc_1_10    # 1/10 RC car on an RC-sized road
    python scripts/drive_expert.py --seed 7 --laps 2
    python scripts/drive_expert.py --screenshot out.png --frames 200   # save one image, then quit

Keys: Esc or close the window to quit. Every lap gets a new random road and look.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # make `import fsd5` work

from fsd5.core.types import PROFILES
from fsd5.core.geometry import vehicle_to_world
from fsd5.expert.expert import GroundTruthExpert
from fsd5.sim.sim_vehicle import SimVehicle
from fsd5.viz.viewer import Viewer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full_size_sedan", choices=sorted(PROFILES))
    ap.add_argument("--map", default=None, choices=["city", "suburban", "rural"],
                    help="map type (default: a random one each lap)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--frames", type=int, default=0, help="stop after this many frames (0 = no limit)")
    ap.add_argument("--screenshot", default="", help="save the final frame to this PNG path")
    ap.add_argument("--realtime", action="store_true", help="slow down to real time")
    args = ap.parse_args()

    profile = PROFILES[args.profile]
    sim = SimVehicle(profile, seed=args.seed, map_name=args.map)
    expert = GroundTruthExpert(profile)
    viewer = Viewer(sim)

    frame = 0
    running = True
    for lap in range(args.laps):
        obs = sim.reset(new_track=True)
        travelled, last_s = 0.0, None
        while running:
            gt = sim.ground_truth()
            # Track distance travelled to detect a completed lap (handles wrap-around at s = length).
            if last_s is not None:
                ds = (gt.s - last_s) % sim.track.length
                travelled += ds if ds < sim.track.length / 2 else 0.0
            last_s = gt.s
            if travelled >= sim.track.length:
                break

            controls = expert.drive(gt)
            # The follower's target is in the vehicle frame of the CURRENT pose,
            # so convert it to world coordinates before the car moves.
            st = gt.state
            target_world = vehicle_to_world(expert.follower.debug.target_vehicle[None, :],
                                            st.x, st.y, st.yaw)[0]
            t0 = time.perf_counter()
            obs = sim.act(controls)
            frame += 1
            running = viewer.draw(obs, target_world, [
                f"lap {lap + 1}/{args.laps}  t={obs.timestamp:5.1f}s  frame {frame}",
                f"speed {obs.speed:5.2f} m/s  target {expert.last_plan.target_speed:5.2f}",
                f"steer {controls.steer:+.2f}  throttle {controls.throttle:+.2f}",
                f"lane offset {gt.d + 0.5 * sim.track.road.lane_width:+.2f} m",
            ])
            if args.realtime:
                time.sleep(max(0.0, sim.control_dt - (time.perf_counter() - t0)))
            if args.frames and frame >= args.frames:
                running = False
        if not running:
            break

    if args.screenshot:
        viewer.save(args.screenshot)
        print("saved", args.screenshot)
    viewer.close()


if __name__ == "__main__":
    main()
