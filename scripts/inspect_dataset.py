"""
scripts/inspect_dataset.py — Look at a dataset: statistics + a frame-by-frame viewer.

Usage:
    python scripts/inspect_dataset.py data/full_size_sedan_v2            # stats + viewer
    python scripts/inspect_dataset.py data/full_size_sedan_v2 --stats    # stats only
    python scripts/inspect_dataset.py data/x --episode 3 --frame 120 --screenshot f.png

Viewer keys:
    Space  play / pause          Left / Right  previous / next frame
    Up / Down  next / previous episode          Esc  quit

The labelled waypoints are drawn ON the camera image by projecting them with
the pinhole model (fsd5/core/projection.py). If the dots don't sit on the
lane centre, either the labels or the camera math are wrong. This is the
single most useful check you can do on a driving dataset.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fsd5.core.projection import project_vehicle_points
from fsd5.core.types import CameraSpec
from fsd5.data.dataset_io import list_episodes, load_episode, load_meta

SCALE = 4


def text_histogram(values: np.ndarray, lo: float, hi: float, bins: int = 15, width: int = 40) -> str:
    counts, edges = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
    top = max(counts.max(), 1)
    return "\n".join(f"  {edges[i]:+7.2f} .. {edges[i + 1]:+7.2f} | {'#' * int(width * c / top)} {c}"
                     for i, c in enumerate(counts))


def print_stats(data_dir: str) -> None:
    meta = load_meta(data_dir)
    paths = list_episodes(data_dir)
    cols = {k: [] for k in ("expert_steer", "lane_error", "speed", "speed_limit", "target_speed",
                            "noise_steer", "heading_error")}
    lengths, noisy, lane_frac, per_map = [], 0, [], {}
    for p in paths:
        with np.load(p) as z:          # read only the small arrays, not the images
            for k in cols:
                cols[k].append(z[k])
            T = len(z["speed"])
            lengths.append(T)
            noisy += bool(z["noisy"])
            lane_frac.append(z["lane_error"] / float(z["lane_width"]))   # each map has its own lane width
            per_map.setdefault(str(z["map"]), []).append(T)
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    lane_frac = np.concatenate(lane_frac)
    full = meta["config"]["frames_per_episode"]

    print(f"dataset: {data_dir}")
    print(f"  vehicle profile : {meta['profile']['name']}")
    print(f"  episodes        : {len(paths)} ({noisy} with steering noise)")
    print(f"  frames          : {sum(lengths)}  ({sum(l < full for l in lengths)} episodes cut short)")
    print(f"  plan            : {meta['config']['plan']['n_waypoints']} waypoints, "
          f"{meta['config']['plan']['spacing']:.3f} m apart")
    print("  maps            : " + ", ".join(f"{m} {len(v)} episodes / {sum(v)} frames"
                                            for m, v in sorted(per_map.items())))
    print(f"  speed           : mean {cols['speed'].mean():.2f} m/s, max {cols['speed'].max():.2f}")
    print(f"  target / limit  : mean {np.mean(cols['target_speed'] / cols['speed_limit']):.2f} "
          f"(1.0 = at the limit; lower = slowing for bends)")
    print(f"  frames being pushed by noise: {np.mean(cols['noise_steer'] != 0) * 100:.1f}%")
    print("\nlane error as a fraction of lane width  [+ = left of centre]")
    print(text_histogram(lane_frac, -0.6, 0.6))
    print("\nexpert steering command  [+ = left]")
    print(text_histogram(cols["expert_steer"], -1, 1))


def viewer(data_dir: str, episode: int, frame: int, screenshot: str) -> None:
    import pygame

    meta = load_meta(data_dir)
    cam = CameraSpec(**meta["camera"])
    paths = list_episodes(data_dir)
    pygame.init()
    W, H = cam.width * SCALE, cam.height * SCALE
    screen = pygame.display.set_mode((W, H + 60))
    pygame.display.set_caption("FSD-5 dataset inspector")
    font = pygame.font.SysFont("consolas", 15)
    clock = pygame.time.Clock()

    ep_data, loaded, playing = None, -1, False
    while True:
        if loaded != episode:
            ep_data, loaded = load_episode(paths[episode]), episode
            frame = min(frame, len(ep_data["speed"]) - 1)
        T = len(ep_data["speed"])

        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    playing = not playing
                elif e.key == pygame.K_RIGHT:
                    frame = min(frame + 1, T - 1)
                elif e.key == pygame.K_LEFT:
                    frame = max(frame - 1, 0)
                elif e.key == pygame.K_UP:
                    episode, frame = (episode + 1) % len(paths), 0
                elif e.key == pygame.K_DOWN:
                    episode, frame = (episode - 1) % len(paths), 0
        if loaded != episode:
            continue

        img = ep_data["images"][frame]
        surf = pygame.transform.scale(pygame.surfarray.make_surface(img.swapaxes(0, 1)), (W, H))
        screen.fill((0, 0, 0))
        screen.blit(surf, (0, 0))

        # Project the label waypoints onto the image and connect them.
        uv, vis = project_vehicle_points(cam, ep_data["waypoints"][frame])
        pts = [(float(u * SCALE), float(v * SCALE)) for (u, v), ok in zip(uv, vis) if ok]
        if len(pts) >= 2:
            pygame.draw.lines(screen, (0, 220, 255), False, pts, 2)
        for p in pts:
            pygame.draw.circle(screen, (0, 220, 255), p, 5)

        n = ep_data["noise_steer"][frame]
        lines = [
            f"episode {episode + 1}/{len(paths)}  frame {frame + 1}/{T}  "
            f"{ep_data['map']}  speed {ep_data['speed'][frame]:.2f} -> target {ep_data['target_speed'][frame]:.2f}"
            f"  (limit {ep_data['speed_limit'][frame]:.2f}) m/s",
            f"expert steer {ep_data['expert_steer'][frame]:+.2f}  noise {n:+.2f}  "
            f"lane err {ep_data['lane_error'][frame]:+.2f} m" + ("   << SWERVE" if n != 0 else ""),
        ]
        for k, line in enumerate(lines):
            screen.blit(font.render(line, True, (255, 255, 255)), (6, H + 6 + 22 * k))
        pygame.display.flip()

        if screenshot:
            pygame.image.save(screen, screenshot)
            print("saved", screenshot)
            pygame.quit()
            return
        if playing:
            frame += 1
            if frame >= T:
                episode, frame = (episode + 1) % len(paths), 0
        clock.tick(20)                       # 20 frames per second = real time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--stats", action="store_true", help="print statistics only")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--screenshot", default="")
    args = ap.parse_args()
    print_stats(args.data_dir)
    if not args.stats:
        viewer(args.data_dir, args.episode, args.frame, args.screenshot)


if __name__ == "__main__":
    main()
