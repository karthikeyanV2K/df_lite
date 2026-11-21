"""Run the remaining P0.3 and P0.4 CPT arms sequentially, one log per arm.

Skips any arm whose runs/<name>/ckpt.pt already exists, so the script is
resumable. The seed-1337 pilots are launched separately and copied into
runs/p03_{a,b}_s1337 after their in-distribution read passes.

Usage:
  python scripts/run_p03_p04.py
  python scripts/run_p03_p04.py --only p03 p04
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

ARMS = [
    ("p03_a_s2024", "data/p03_a_xfer", 2024),
    ("p03_a_s7", "data/p03_a_xfer", 7),
    ("p03_b_s2024", "data/p03_b_xfer", 2024),
    ("p03_b_s7", "data/p03_b_xfer", 7),
    ("p04_cpt_s1337", "data/p04_xfer", 1337),
    ("p04_cpt_s2024", "data/p04_xfer", 2024),
    ("p04_cpt_s7", "data/p04_xfer", 7),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=None, help="substrings of arm names to run")
    args = ap.parse_args()

    for name, data, seed in ARMS:
        if args.only and not any(o in name for o in args.only):
            continue
        out = ROOT / "runs" / name
        if (out / "ckpt.pt").exists():
            print(f"skip {name}: checkpoint exists", flush=True)
            continue
        log_path = ROOT / f"runs_{name}.log"
        cmd = [
            sys.executable, str(ROOT / "train" / "cpt_h4.py"),
            "--ckpt", str(ROOT / BASE[seed]),
            "--h4", str(ROOT / data),
            "--replay", str(ROOT / "data" / "observe1_xfer"),
            "--steps", "5000", "--batch_size", "128", "--lr", "5e-4",
            "--warmup", "100", "--replay_frac", "0.75",
            "--eval_every", "500", "--eval_limit", "200", "--save_every", "1000",
            "--seed", str(seed), "--out", str(out),
        ]
        print(f"\n=== {name} (base {seed}, data {data}) ===", flush=True)
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print(f"FAILED {name}; see {log_path}", flush=True)
            raise SystemExit(proc.returncode)
        print(f"done {name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
