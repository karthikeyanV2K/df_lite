"""How often does the training corpus literally repeat an n-gram?

P6 needs to pick the n-gram order `k` of the training-side unlikelihood
penalty BEFORE any GPU spend. The penalty fires on a target position when the
k-gram ending at that position already occurred earlier in the same 1,024-token
window. So the quantity that decides the design is the PREVALENCE of that
event in natural text:

  * too high  -> the penalty touches most of the corpus and the language model
                 is damaged for a failure that only happens at generation time
  * too low   -> the penalty almost never fires on natural text, so it cannot
                 teach anything about escaping a loop

This script measures the prevalence on the real corpus (train.bin windows and
val.bin windows) and on a synthetic degenerate loop, where the prevalence must
be near 1.0 inside the repeated span or the penalty cannot see the failure it
is meant to fix.

Nothing here touches a checkpoint or the GPU.

Usage:
    python scripts/repeat_prevalence.py \
        --train_bin kaggle/out_data/pretrain_data/train.bin \
        --val_bin   kaggle/out_data/pretrain_data/val.bin \
        --windows 64 --out data/curves/repeat_prevalence.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

# The canonical copy-position rule lives with the trainer, so the prevalence
# measured for the design and the mask used in training can never drift.
from pretrain_ul import copy_mask  # noqa: E402

K_ORDERS = (4, 6, 8, 12, 16)


def prevalence(rows: list[np.ndarray], k: int) -> dict:
    hits = 0
    total = 0
    per_row = []
    for row in rows:
        m = copy_mask(row, k)
        h = int(m.sum())
        hits += h
        total += int(m.shape[0])
        per_row.append(h / max(1, m.shape[0]))
    return {"k": k, "prevalence": hits / max(1, total),
            "per_window_mean": float(np.mean(per_row)),
            "per_window_max": float(np.max(per_row)),
            "hits": hits, "positions": total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_bin", default=str(ROOT / "kaggle/out_data/pretrain_data/train.bin"))
    ap.add_argument("--val_bin", default=str(ROOT / "kaggle/out_data/pretrain_data/val.bin"))
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=424243)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    tr = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    va = np.memmap(args.val_bin, dtype=np.uint16, mode="r")

    def sample(corpus: np.memmap, n: int) -> list[np.ndarray]:
        hi = len(corpus) - args.block - 1
        starts = rng.integers(0, hi, size=n)
        return [np.asarray(corpus[s:s + args.block]).astype(np.int64) for s in starts]

    train_rows = sample(tr, args.windows)
    val_rows = sample(va, min(args.windows, 8))

    # Synthetic degenerate loop: a 40-token span repeated to fill the window.
    base = np.arange(40, dtype=np.int64) + 100
    loop_row = np.tile(base, args.block // 40 + 1)[:args.block]

    out = {
        "meta": {"train_bin": args.train_bin, "val_bin": args.val_bin,
                 "windows": args.windows, "block": args.block, "seed": args.seed,
                 "definition": "mask[i] = the k-gram row[i-k+1:i+1] occurred "
                               "earlier in the same window (canonical rule: "
                               "train/pretrain_ul.py copy_mask); prevalence = "
                               "share of positions with mask True"},
        "train": [prevalence(train_rows, k) for k in K_ORDERS],
        "val": [prevalence(val_rows, k) for k in K_ORDERS],
        "synthetic_loop": [prevalence([loop_row], k) for k in K_ORDERS],
    }

    print(f"{'k':>3} | {'train prev':>10} {'max win':>8} | {'val prev':>9} | {'loop prev':>9}")
    for t, v, s in zip(out["train"], out["val"], out["synthetic_loop"]):
        print(f"{t['k']:>3} | {t['prevalence']:>10.4f} {t['per_window_max']:>8.4f} "
              f"| {v['prevalence']:>9.4f} | {s['prevalence']:>9.4f}")

    if args.out:
        p = ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
