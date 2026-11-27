"""
scripts/train.py — Train the FSD-5 network on a dataset made by generate_dataset.py.

Usage (from the repo root):
    python scripts/train.py                                   # data/full_size_sedan_v2 -> runs/sedan_v2
    python scripts/train.py --data data/rc_1_10_v2 --out runs/rc_v2
    python scripts/train.py --epochs 2 --max-batches 50       # quick smoke test

Output folder:
    best.pt   weights with the lowest validation error (what you drive with)
    last.pt   weights after the final epoch
    log.csv   one row per epoch: losses, ADE/FDE in metres, learning rate, time

The first run also builds a cache next to the dataset (data/<name>/cache/, ~2 GB).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fsd5.learn.train import TrainConfig, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("data", "full_size_sedan_v2"))
    ap.add_argument("--out", default=os.path.join("runs", "sedan_v2"))
    ap.add_argument("--epochs", type=int, default=20, help="maximum; early stopping usually ends sooner")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = default)")
    ap.add_argument("--max-batches", type=int, default=0, help="limit batches per epoch (testing)")
    args = ap.parse_args()

    best = train(TrainConfig(data_dir=args.data, out_dir=args.out, epochs=args.epochs,
                             batch_size=args.batch_size, lr=args.lr, threads=args.threads,
                             max_batches_per_epoch=args.max_batches),
                 log=lambda msg: print(msg, flush=True))
    print(f"done. Let it drive:  python scripts/drive_fsd5.py --checkpoint {best}")


if __name__ == "__main__":
    main()
