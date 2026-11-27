"""
fsd5/learn/train.py — Teach FSD5Net to predict the expert's Plan from camera frames.

Explanation: docs/09_training.md.

The loop, in one breath:
  for each epoch:
      shuffle the training frames
      for each mini-batch of 128 frames:
          1. build inputs (3 stacked frames + speed) and labels (Plan, normalized)
          2. add random camera noise                          (augmentation)
          3. forward pass: prediction = model(inputs)
          4. loss = how wrong the prediction is                (Huber loss)
          5. backward pass: d(loss)/d(every weight)            (backpropagation)
          6. nudge every weight downhill                       (AdamW optimizer)
      measure error on validation episodes the model never trains on
      keep the checkpoint with the lowest validation error
"""

from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from fsd5.brain.model import FSD5Net, ModelConfig, count_parameters, save_checkpoint
from fsd5.brain.preprocess import FRAME_OFFSETS
from fsd5.data.dataset_io import load_meta

from .cache import TrainingCache, build_cache


@dataclass
class TrainConfig:
    data_dir: str
    out_dir: str
    epochs: int = 20
    patience: int = 4              # stop after this many epochs without a better validation ADE
    batch_size: int = 128
    lr: float = 1e-3               # peak learning rate (step size of gradient descent)
    weight_decay: float = 1e-4     # gently pulls weights towards 0 (regularization)
    warmup_steps: int = 300        # ramp the learning rate up from 0 at the start
    val_fraction: float = 0.15     # share of EPISODES held out for validation
    speed_loss_weight: float = 0.5
    seed: int = 0
    threads: int = 0               # 0 = let PyTorch decide
    max_batches_per_epoch: int = 0 # 0 = all (small numbers are for quick tests)


# ----------------------------------------------------------------- batches
def split_episodes(cache: TrainingCache, val_fraction: float):
    """
    Hold out whole EPISODES, not random frames. Neighbouring frames are almost
    identical; if frame 100 were in training and frame 101 in validation, the
    validation score would measure memorization, not driving skill.
    """
    n_ep = int(cache.episode.max()) + 1
    n_val = max(1, int(round(n_ep * val_fraction)))
    val_eps = np.arange(n_ep - n_val, n_ep)                 # the last episodes
    is_val = np.isin(cache.episode, val_eps)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def make_batch(cache: TrainingCache, idx: np.ndarray, rng: np.random.Generator | None):
    """
    Gather a mini-batch. idx: frame numbers (the "now" frame of each sample).
    Returns torch tensors: frames (B, 9, H, W) float 0..255, speed (B,), speed_limit (B,),
    waypoints (B, n, 2), target_speed (B,).
    """
    order = np.argsort(idx)                                 # sorted reads are faster from disk
    idx = idx[order]
    stack = cache.stack[idx]                                # (B, 3) frame numbers to stack
    flat = np.unique(stack)                                 # read each needed frame once
    imgs = cache.frames[flat]                               # (U, 3, H, W) uint8, from the memmap
    pos = np.searchsorted(flat, stack)                      # where each stacked frame landed in imgs
    x = imgs[pos]                                           # (B, 3 frames, 3 colours, H, W)
    B, K, C, H, W = x.shape
    x = torch.from_numpy(x.reshape(B, K * C, H, W)).float()

    if rng is not None:
        # Augmentation 1: camera grain, at this episode's noise level (doc 07, section 3).
        sigma = torch.from_numpy(cache.pixel_noise[idx]).view(B, 1, 1, 1)
        x = x + torch.randn_like(x) * sigma
        # Augmentation 2: small exposure (gain) and offset changes per sample.
        gain = torch.from_numpy(rng.uniform(0.85, 1.15, (B, 1, 1, 1)).astype(np.float32))
        bias = torch.from_numpy(rng.uniform(-12, 12, (B, 1, 1, 1)).astype(np.float32))
        # Augmentation 3: colour cast. Each of R, G, B gets its own small gain (the
        # same for all 3 stacked frames), like a different camera's white balance.
        cast = rng.uniform(0.92, 1.08, (B, 1, 3, 1, 1)).astype(np.float32)
        cast = torch.from_numpy(np.broadcast_to(cast, (B, K, 3, 1, 1)).reshape(B, K * 3, 1, 1).copy())
        x = (x * gain * cast + bias).clamp_(0, 255)

    speed = torch.from_numpy(cache.speed[idx])
    limit = torch.from_numpy(cache.speed_limit[idx])
    wp = torch.from_numpy(cache.waypoints[idx])
    ts = torch.from_numpy(cache.target_speed[idx])
    return x, speed, limit, wp, ts


# ----------------------------------------------------------------- metrics
def loss_fn(model: FSD5Net, out, wp, ts, speed_w: float):
    """
    Huber ("smooth L1") loss on normalized outputs:
      small errors (< 1)  -> squared, like mean-squared error (smooth near the answer)
      large errors (>= 1) -> linear, like absolute error (one weird frame can't dominate)
    """
    target = model.encode_targets(wp, ts)
    n = model.cfg.n_waypoints * 2
    wp_loss = F.smooth_l1_loss(out[:, :n], target[:, :n])
    sp_loss = F.smooth_l1_loss(out[:, n], target[:, n])
    return wp_loss + speed_w * sp_loss


@torch.no_grad()
def evaluate(model: FSD5Net, cache: TrainingCache, idx: np.ndarray, cfg: TrainConfig) -> dict:
    """
    Metrics in REAL units on held-out frames:
      ADE: average displacement error, mean distance (m) between predicted and true waypoints
      FDE: final displacement error, same for the farthest waypoint only
      speed_mae: mean absolute error of the target speed (m/s)
    """
    model.eval()                                            # dropout off, BatchNorm uses running stats
    tot = {"loss": 0.0, "ade": 0.0, "fde": 0.0, "speed_mae": 0.0}
    n = 0
    for b in range(0, len(idx), 256):
        x, s, lim, wp, ts = make_batch(cache, idx[b:b + 256], rng=None)
        out = model(x, s, lim)
        pwp, pts = model.decode(out)
        dist = torch.linalg.norm(pwp - wp, dim=2)           # (B, n) metres
        k = len(s)
        tot["loss"] += loss_fn(model, out, wp, ts, cfg.speed_loss_weight).item() * k
        tot["ade"] += dist.mean(1).sum().item()
        tot["fde"] += dist[:, -1].sum().item()
        tot["speed_mae"] += (pts - ts).abs().sum().item()
        n += k
    return {k: v / n for k, v in tot.items()}


def lr_at(step: int, total: int, cfg: TrainConfig) -> float:
    """Linear warm-up, then cosine decay to 0: big steps early, fine steps at the end."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    p = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


# -------------------------------------------------------------------- main
def train(cfg: TrainConfig, log=print) -> str:
    """Run training. Returns the path of the best checkpoint."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    os.makedirs(cfg.out_dir, exist_ok=True)

    cache = TrainingCache(build_cache(cfg.data_dir))
    meta = load_meta(cfg.data_dir)
    train_idx, val_idx = split_episodes(cache, cfg.val_fraction)
    _, _, H, W = cache.frames.shape

    mcfg = ModelConfig(in_channels=3 * len(FRAME_OFFSETS), in_height=H, in_width=W,
                       n_waypoints=cache.waypoints.shape[1],
                       max_speed=float(meta["profile"]["max_speed"]))
    if meta.get("format_version", 1) < 2:
        raise ValueError("dataset is format v1 (no speed limits); regenerate it with generate_dataset.py")
    model = FSD5Net(mcfg)
    # Output normalization from TRAINING labels only (validation must stay unseen).
    model.wp_mean.copy_(torch.from_numpy(cache.waypoints[train_idx].mean(0)))
    model.wp_std.copy_(torch.from_numpy(cache.waypoints[train_idx].std(0) + 1e-6))
    log(f"model: {count_parameters(model):,} parameters, input {mcfg.in_channels}x{H}x{W}")
    log(f"data: {len(train_idx)} training frames, {len(val_idx)} validation frames")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    bs = cfg.batch_size
    per_epoch = len(train_idx) // bs
    if cfg.max_batches_per_epoch:
        per_epoch = min(per_epoch, cfg.max_batches_per_epoch)
    total = per_epoch * cfg.epochs

    best_path = os.path.join(cfg.out_dir, "best.pt")
    best_ade, best_epoch, step = float("inf"), 0, 0
    with open(os.path.join(cfg.out_dir, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "val_ade_m", "val_fde_m", "val_speed_mae", "lr", "seconds"])
        for epoch in range(1, cfg.epochs + 1):
            model.train()                                       # dropout on, BatchNorm learns stats
            perm = rng.permutation(train_idx)
            t0, run = time.time(), 0.0
            for b in range(per_epoch):
                x, s, lim, wp, ts = make_batch(cache, perm[b * bs:(b + 1) * bs], rng)
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, total, cfg)
                out = model(x, s, lim)                          # forward
                loss = loss_fn(model, out, wp, ts, cfg.speed_loss_weight)
                opt.zero_grad(set_to_none=True)                 # clear last step's gradients
                loss.backward()                                 # backpropagation
                opt.step()                                      # update weights
                run += loss.item()
                step += 1
                if (b + 1) % 50 == 0:
                    log(f"  epoch {epoch} batch {b + 1}/{per_epoch}  loss {run / (b + 1):.4f}")
            m = evaluate(model, cache, val_idx, cfg)
            secs = time.time() - t0
            log(f"epoch {epoch}/{cfg.epochs}  train {run / per_epoch:.4f}  val {m['loss']:.4f}  "
                f"ADE {m['ade']:.3f} m  FDE {m['fde']:.3f} m  speed err {m['speed_mae']:.2f} m/s  ({secs:.0f}s)")
            w.writerow([epoch, run / per_epoch, m["loss"], m["ade"], m["fde"], m["speed_mae"],
                        opt.param_groups[0]["lr"], secs])
            f.flush()
            extra = {"profile": meta["profile"]["name"], "camera": meta["camera"],
                     "frame_offsets": list(FRAME_OFFSETS), "epoch": epoch, "val": m,
                     "train_config": asdict(cfg)}
            save_checkpoint(os.path.join(cfg.out_dir, "last.pt"), model, extra)
            if m["ade"] < best_ade:
                best_ade, best_epoch = m["ade"], epoch
                save_checkpoint(best_path, model, extra)
                log(f"  new best -> {best_path}")
            elif epoch - best_epoch >= cfg.patience:
                # EARLY STOPPING: validation hasn't improved for `patience` epochs.
                # More training would only fit the training roads more tightly (doc 09).
                log(f"no improvement for {cfg.patience} epochs: stopping (best was epoch {best_epoch})")
                break
    return best_path
