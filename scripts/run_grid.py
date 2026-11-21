"""
Run the STRUCTURE-1 training grid.

Replaces the PowerShell runner because `powershell -File` mangles comma
separated argument lists. Python + subprocess has no such problem.

Examples:
  python scripts/run_grid.py --data_prefix structure1 --splits digit carry length --seeds 1337
  python scripts/run_grid.py --data_prefix s1b --splits iid length digit carry --seeds 1337 2024 7
  python scripts/run_grid.py --data_prefix s1b --splits length --seeds 1337 --steps 6000 --tag b6k
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_prefix", type=str, required=True, help="e.g. structure1 or s1b")
    ap.add_argument("--splits", type=str, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1337])
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_limit", type=int, default=200)
    ap.add_argument("--tag", type=str, default="control")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--force", action="store_true", help="rerun even if result.json exists")
    args = ap.parse_args()

    runs = 0
    for split in args.splits:
        data = ROOT / "data" / f"{args.data_prefix}_{split}"
        if not data.exists():
            print(f"SKIP {split}: missing {data}", flush=True)
            continue
        for seed in args.seeds:
            out = ROOT / "runs" / f"{args.tag}_{args.data_prefix}_{split}_s{seed}"
            if (out / "result.json").exists() and not args.force:
                print(f"SKIP {out.name} (already done)", flush=True)
                continue

            cmd = [
                sys.executable, "-u", str(ROOT / "train" / "train.py"),
                "--data", str(data), "--out", str(out),
                "--n_layer", str(args.n_layer), "--n_head", str(args.n_head),
                "--n_embd", str(args.n_embd), "--block_size", "32",
                "--batch_size", str(args.batch_size), "--steps", str(args.steps),
                "--lr", str(args.lr), "--warmup", "200",
                "--eval_every", "1000", "--eval_limit", str(args.eval_limit),
                "--log_every", "500", "--seed", str(seed),
                "--device", args.device,
            ]
            print(f"=== {split} seed={seed} -> {out.name}", flush=True)
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=ROOT)
            if proc.returncode != 0:
                print(f"FAILED {split} seed={seed} (exit {proc.returncode})", flush=True)
                continue
            print(f"done in {(time.time() - t0) / 60:.1f} min\n", flush=True)
            runs += 1

    print(f"grid finished ({runs} new runs)")


if __name__ == "__main__":
    main()
