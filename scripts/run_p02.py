"""Run the three P0.2 budget-matched H4 arms sequentially, one log per arm.

Skips any arm whose runs/<name>/ckpt.pt already exists, so the script is
resumable. Recipe = the frozen CPT recipe (5,000 steps), data = the UNCHANGED
H4 data directory.

Usage:
  python scripts/run_p02.py
  python scripts/run_p02.py --only 1337
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = {
    1337: "kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt",
    2024: "kaggle/out_s2024/dflite/runs/observe1_xfer_s2024/ckpt.pt",
    7: "kaggle/out_s7/dflite/runs/observe1_xfer_s7/ckpt.pt",
}
SEEDS = [1337, 2024, 7]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", type=int, default=None, help="seeds to run")
    args = ap.parse_args()

    for seed in SEEDS:
        if args.only and seed not in args.only:
            continue
        name = f"p02_h45k_s{seed}"
        out = ROOT / "runs" / name
        if (out / "ckpt.pt").exists():
            print(f"skip {name}: checkpoint exists", flush=True)
            continue
        log_path = ROOT / f"runs_{name}.log"
        cmd = [
            sys.executable, str(ROOT / "train" / "cpt_h4.py"),
            "--ckpt", str(ROOT / BASE[seed]),
            "--h4", str(ROOT / "data" / "h4_xfer"),
            "--replay", str(ROOT / "data" / "observe1_xfer"),
            "--steps", "5000", "--batch_size", "128", "--lr", "5e-4",
            "--warmup", "100", "--replay_frac", "0.75",
            "--eval_every", "500", "--eval_limit", "200", "--save_every", "1000",
            "--seed", str(seed), "--out", str(out),
        ]
        print(f"\n=== {name} (base {seed}, data data/h4_xfer) ===", flush=True)
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print(f"FAILED {name}; see {log_path}", flush=True)
            raise SystemExit(proc.returncode)
        print(f"done {name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
