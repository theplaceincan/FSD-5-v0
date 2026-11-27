"""
fsd5/learn/cache.py — Pre-process a dataset once into a fast, disk-backed training cache.

Explanation: docs/09_training.md, section "Feeding the data".

The raw dataset is ~125 compressed .npz files. Decompressing and cropping
them every epoch would be slow, and holding all ~2 GB of frames in RAM may
not fit. So we do the work ONCE and write:

  cache/frames.u8     every cropped frame, back to back, raw bytes: shape (N, 3, H, W) uint8
  cache/index.npz     small per-frame arrays: labels, speed, episode id, stacking indices, ...

The trainer opens frames.u8 with np.memmap ("memory map"): the operating
system treats the file as if it were an array in memory and loads only the
parts that are actually touched, keeping recently used parts cached in RAM.
"""

from __future__ import annotations

import json
import os

import numpy as np

from fsd5.brain.preprocess import FRAME_OFFSETS, crop_top, prepare_frame, stack_indices
from fsd5.core.types import CameraSpec
from fsd5.data.dataset_io import list_episodes, load_episode, load_meta

CACHE_VERSION = 2       # v2: speed limit + map per frame


class TrainingCache:
    """Read access to a built cache. All arrays are indexed by global frame number."""

    def __init__(self, cache_dir: str):
        with open(os.path.join(cache_dir, "cache.json")) as f:
            self.info = json.load(f)
        shape = tuple(self.info["frames_shape"])
        self.frames = np.memmap(os.path.join(cache_dir, "frames.u8"), dtype=np.uint8,
                                mode="r", shape=shape)
        with np.load(os.path.join(cache_dir, "index.npz")) as z:
            self.waypoints = z["waypoints"]          # (N, n, 2) float32, metres
            self.target_speed = z["target_speed"]    # (N,)
            self.speed = z["speed"]                  # (N,)
            self.speed_limit = z["speed_limit"]      # (N,) m/s
            self.map = z["map"]                      # (N,) map name of each frame's episode
            self.pixel_noise = z["pixel_noise"]      # (N,) per-frame copy of the episode's noise level
            self.episode = z["episode"]              # (N,) episode id of each frame
            self.stack = z["stack"]                  # (N, len(FRAME_OFFSETS)) frame indices to stack
        self.n = len(self.speed)


def cache_dir_for(data_dir: str) -> str:
    return os.path.join(data_dir, "cache")


def build_cache(data_dir: str, verbose: bool = True) -> str:
    """Create (or reuse) the cache for a dataset folder. Returns the cache folder."""
    out = cache_dir_for(data_dir)
    marker = os.path.join(out, "cache.json")
    if os.path.exists(marker):
        with open(marker) as f:
            if json.load(f).get("version") == CACHE_VERSION:
                return out                                  # already built
    os.makedirs(out, exist_ok=True)

    meta = load_meta(data_dir)
    cam = CameraSpec(**meta["camera"])
    paths = list_episodes(data_dir)

    # Pass 1: count frames (reads only the small "speed" array of each file).
    lengths = []
    for p in paths:
        with np.load(p) as z:
            lengths.append(len(z["speed"]))
    n = sum(lengths)
    h = cam.height - crop_top(cam)
    shape = (n, 3, h, cam.width)

    # Pass 2: write cropped frames straight into the on-disk array, episode by episode,
    # so at most one episode is ever in memory.
    tmp_frames = os.path.join(out, "frames.u8.tmp")
    frames = np.memmap(tmp_frames, dtype=np.uint8, mode="w+", shape=shape)
    cols = {k: [] for k in ("waypoints", "target_speed", "speed", "speed_limit", "map",
                            "pixel_noise", "episode", "stack")}
    start = 0
    for e, (p, T) in enumerate(zip(paths, lengths)):
        ep = load_episode(p)
        for t in range(T):
            frames[start + t] = prepare_frame(ep["images"][t], cam)
        cols["waypoints"].append(ep["waypoints"])
        cols["target_speed"].append(ep["target_speed"])
        cols["speed"].append(ep["speed"])
        cols["speed_limit"].append(ep["speed_limit"])
        cols["map"].append(np.full(T, str(ep["map"])))
        cols["pixel_noise"].append(np.full(T, ep["pixel_noise"], np.float32))
        cols["episode"].append(np.full(T, e, np.int32))
        cols["stack"].append(np.array([stack_indices(start + t, start) for t in range(T)], np.int64))
        start += T
        if verbose:
            print(f"\r  caching episode {e + 1}/{len(paths)}", end="", flush=True)
    frames.flush()
    del frames                                               # close the file before renaming it
    os.replace(tmp_frames, os.path.join(out, "frames.u8"))
    np.savez(os.path.join(out, "index.npz"), **{k: np.concatenate(v) for k, v in cols.items()})
    with open(marker, "w") as f:                             # written last = "cache is complete"
        json.dump({"version": CACHE_VERSION, "frames_shape": shape, "frame_offsets": FRAME_OFFSETS,
                   "n_episodes": len(paths)}, f)
    if verbose:
        print(f"\n  cache: {n} frames, {np.prod(shape) / 1e9:.2f} GB -> {out}")
    return out
