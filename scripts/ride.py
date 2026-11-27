"""
scripts/ride.py — Passenger mode: ride along while FSD-5 drives.

Usage (from the repo root):
    python scripts/ride.py                          # FSD-5 (runs/sedan_v2/best.pt), random map
    python scripts/ride.py --map city
    python scripts/ride.py --expert                 # ride with the ground-truth expert instead
    python scripts/ride.py --checkpoint runs/my_run/best.pt    (any checkpoint made by train.py)

Keys:
    1 passenger seat   2 chase cam   3 drone   4 FSD-5's eyes   (Tab cycles)
    M  next map type (city -> suburban -> rural)      N  new road, same map type
    Space  pause                                      Esc  quit

The simulation runs in real time when the computer is fast enough. If
rendering takes longer than 50 ms per frame, the world simply runs slower
(the top line shows the real-time factor). Driving is never affected.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fsd5.core.types import PROFILES
from fsd5.expert.expert import GroundTruthExpert
from fsd5.sim.maps import MAP_NAMES
from fsd5.sim.sim_vehicle import SimVehicle
from fsd5.viz.passenger import VIEW_NAMES, PassengerView


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="", choices=["", *MAP_NAMES])
    ap.add_argument("--checkpoint", default=os.path.join("runs", "sedan_v2", "best.pt"))
    ap.add_argument("--expert", action="store_true", help="let the ground-truth expert drive")
    ap.add_argument("--profile", default="full_size_sedan", choices=sorted(PROFILES))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--screenshot", default="", help="save one frame of each view to <name>_<view>.png and quit")
    args = ap.parse_args()

    profile = PROFILES[args.profile]
    map_idx = MAP_NAMES.index(args.map) if args.map else 0
    sim = SimVehicle(profile, seed=args.seed, map_name=MAP_NAMES[map_idx], sensor_noise=True)

    use_expert = args.expert or not os.path.exists(args.checkpoint)
    if use_expert:
        if not args.expert:
            print(f"no checkpoint at {args.checkpoint}: the expert will drive (train one with scripts/train.py)")
        driver, name = GroundTruthExpert(profile), "EXPERT (cheating)"
    else:
        from fsd5.brain.driver import FSD5Driver
        driver, name = FSD5Driver(args.checkpoint, profile), "FSD-5"

    view = PassengerView(sim)
    obs = sim.reset(new_track=True)
    if not use_expert:
        driver.reset()
    paused, wall0, sim0, frame = False, time.perf_counter(), 0.0, 0
    clock_factor = 1.0
    shots = list(VIEW_NAMES) if args.screenshot else []

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                view.close()
                return
            if e.type == pygame.KEYDOWN:
                keys = {pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2, pygame.K_4: 3}
                if e.key in keys:
                    view.view = VIEW_NAMES[keys[e.key]]
                elif e.key == pygame.K_TAB:
                    view.view = VIEW_NAMES[(VIEW_NAMES.index(view.view) + 1) % len(VIEW_NAMES)]
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key in (pygame.K_m, pygame.K_n):
                    if e.key == pygame.K_m:
                        map_idx = (map_idx + 1) % len(MAP_NAMES)
                    obs = sim.reset(new_track=True, map_name=MAP_NAMES[map_idx])
                    if not use_expert:
                        driver.reset()

        t0 = time.perf_counter()
        if use_expert:
            controls = driver.drive(sim.ground_truth())
            plan = driver.last_plan
        else:
            controls = driver.drive(obs)                 # FSD-5: camera in, controls out
            plan = driver.last_plan

        gt = sim.ground_truth()                           # for the info line only
        info = [f"{sim.world.theme.name}  ·  {name}  ·  t={sim.time:6.1f}s  ·  "
                f"lane offset {gt.d + 0.5 * sim.track.road.lane_width:+.2f} m  ·  "
                f"{clock_factor:.2f}x real time" + ("   PAUSED" if paused else "")]
        view.draw(obs, plan, controls, name, info)

        if shots:
            pygame.image.save(view.screen, f"{args.screenshot}_{view.view}.png")
            print("saved", f"{args.screenshot}_{view.view}.png")
            shots.pop(0)
            if not shots:
                view.close()
                return
            view.view = shots[0]
            continue

        if not paused:
            obs = sim.act(controls)
            frame += 1
            # Real-time pacing: if we're ahead of the wall clock, wait; if behind, just run slower.
            spare = sim.control_dt - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)
            if frame % 20 == 0:
                now = time.perf_counter()
                clock_factor = (sim.time - sim0) / max(now - wall0, 1e-6)
                wall0, sim0 = now, sim.time


if __name__ == "__main__":
    main()
