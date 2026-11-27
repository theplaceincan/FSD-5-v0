"""
scripts/generate_dataset.py — Let the expert drive many episodes and save them as training data.

Usage (from the repo root):
    python scripts/generate_dataset.py                                 # ~60k frames, sedan, data/full_size_sedan_v2
    python scripts/generate_dataset.py --profile rc_1_10 --frames 20000
    python scripts/generate_dataset.py --frames 2000 --out data/tiny   # quick test set
    python scripts/generate_dataset.py --resume                        # finish an interrupted run

Episodes are generated in parallel worker processes (--workers), so this
uses several CPU cores. Each episode is fully determined by (--seed, episode
number), so the dataset is identical no matter how many workers you use.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fsd5.core.types import PROFILES
from fsd5.data.recorder import GenConfig, episode_path, record_episode, save_episode, write_meta


def work(cfg: GenConfig, out_dir: str, episode: int) -> tuple[int, int, bool]:
    """Runs inside a worker process: record one episode and write it to disk."""
    data = record_episode(cfg, episode)
    save_episode(out_dir, episode, data)
    n = len(data["speed"])
    return episode, n, n < cfg.frames_per_episode        # (id, frames, was it cut short?)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full_size_sedan", choices=sorted(PROFILES))
    ap.add_argument("--frames", type=int, default=60_000, help="approximate total frames")
    ap.add_argument("--episode-frames", type=int, default=100)
    ap.add_argument("--out", default="", help="output folder (default: data/<profile>_v2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6,
                    help="parallel processes; each needs ~150 MB of RAM (more = faster if you have the memory)")
    ap.add_argument("--resume", action="store_true", help="skip episodes that already exist")
    args = ap.parse_args()

    out = args.out or os.path.join("data", f"{args.profile}_v2")
    os.makedirs(out, exist_ok=True)
    cfg = GenConfig(profile=args.profile, frames_per_episode=args.episode_frames,
                    base_seed=args.seed).resolved()
    n_episodes = math.ceil(args.frames / args.episode_frames)
    write_meta(out, cfg, n_episodes)

    todo = [e for e in range(n_episodes)
            if not (args.resume and os.path.exists(episode_path(out, e)))]
    print(f"{len(todo)} episodes x up to {args.episode_frames} frames -> {out}  ({args.workers} workers)")

    t0, frames, short, done = time.time(), 0, 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, cfg, out, e) for e in todo]
        for f in as_completed(futures):            # handle results in whatever order they finish
            _, n, cut = f.result()
            frames += n
            short += cut
            done += 1
            el = time.time() - t0
            eta = el / done * (len(todo) - done)
            print(f"\r  {done}/{len(todo)} episodes  {frames} frames  "
                  f"{frames / el:6.0f} frames/s  {short} cut short  ETA {eta:5.0f}s", end="", flush=True)
    print(f"\ndone in {time.time() - t0:.0f}s. Inspect with:  python scripts/inspect_dataset.py {out}")


if __name__ == "__main__":      # required on Windows: worker processes re-import this file
    main()
