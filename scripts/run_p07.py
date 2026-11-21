"""Run the three P0.7 blocked-seed H5 CPT arms, then score them.

Arms (one per base checkpoint; only --seed differs from the existing H5 arms):
  h5_cpt_s9001  base s1337  cpt seed 9001
  h5_cpt_s9002  base s2024  cpt seed 9002
  h5_cpt_s9003  base s7     cpt seed 9003

Then evaluate the three new arms AND the three existing H5 arms on the fresh
common rows (data/p07_common), k = 0..6, first 500 rows per k.

Resumable: an existing checkpoint or eval JSON is skipped.

Usage:
  python scripts/run_p07.py            # train + eval
  python scripts/run_p07.py --eval_only
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = {
    9001: "kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt",
    9002: "kaggle/out_s2024/dflite/runs/observe1_xfer_s2024/ckpt.pt",
    9003: "kaggle/out_s7/dflite/runs/observe1_xfer_s7/ckpt.pt",
}
NEW = [(f"h5_cpt_s{s}", s) for s in (9001, 9002, 9003)]
EXISTING = [f"h5_cpt_s{s}" for s in (1337, 2024, 7)]


def train(seed: int) -> None:
    name = f"h5_cpt_s{seed}"
    out = ROOT / "runs" / name
    if (out / "ckpt.pt").exists():
        print(f"skip {name}: checkpoint exists", flush=True)
        return
    cmd = [
        sys.executable, str(ROOT / "train" / "cpt_h4.py"),
        "--ckpt", str(ROOT / BASE[seed]),
        "--h4", str(ROOT / "data" / "h4b_xfer"),
        "--replay", str(ROOT / "data" / "observe1_xfer"),
        "--steps", "5000", "--batch_size", "128", "--lr", "5e-4",
        "--warmup", "100", "--replay_frac", "0.75",
        "--eval_every", "500", "--eval_limit", "200", "--save_every", "1000",
        "--seed", str(seed), "--out", str(out),
    ]
    print(f"\n=== train {name} (base seed {seed}) ===", flush=True)
    t0 = time.time()
    log_path = ROOT / f"runs_{name}.log"
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        print(f"FAILED {name}; see {log_path}", flush=True)
        raise SystemExit(proc.returncode)
    print(f"done {name} in {time.time() - t0:.0f}s", flush=True)


def evaluate() -> None:
    out_dir = ROOT / "runs" / "p07_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    only = ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "indist"]
    for name in [n for n, _ in NEW] + EXISTING:
        ckpt = ROOT / "runs" / name / "ckpt.pt"
        if not ckpt.exists():
            print(f"skip {name}: no checkpoint", flush=True)
            continue
        out = out_dir / f"{name}.json"
        if out.exists():
            print(f"skip {name}: {out.name} exists", flush=True)
            continue
        cmd = [
            sys.executable, str(ROOT / "eval" / "p03_eval.py"),
            "--ckpts", f"{name}={ckpt}",
            "--data", str(ROOT / "data" / "p07_common"),
            "--limit", "500",
            "--only", *only,
            "--out", str(out),
        ]
        print(f"\n=== eval {name} ===", flush=True)
        t0 = time.time()
        log_path = ROOT / f"runs_p07_eval_{name}.log"
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print(f"FAILED eval {name}; see {log_path}", flush=True)
            raise SystemExit(proc.returncode)
        print(f"done eval {name} in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()
    if not args.eval_only:
        for _, seed in NEW:
            train(seed)
    evaluate()


if __name__ == "__main__":
    main()
