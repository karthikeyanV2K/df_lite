"""Run the P0.6 retention battery: 12 checkpoints x 16 cells x 300 rows.

Resumable: an existing output JSON is skipped.

Usage:
  python scripts/run_p06_eval.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BASE = {
    "obs1_s1337": "kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt",
    "obs1_s2024": "kaggle/out_s2024/dflite/runs/observe1_xfer_s2024/ckpt.pt",
    "obs1_s7": "kaggle/out_s7/dflite/runs/observe1_xfer_s7/ckpt.pt",
}
ARMS = [f"h{f}_cpt_s{s}" for f in ("4", "5", "6") for s in (1337, 2024, 7)]
JOBS = [(name, path) for name, path in BASE.items()] + \
       [(name, f"runs/{name}/ckpt.pt") for name in ARMS]


def main() -> None:
    out_dir = ROOT / "runs" / "p06_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ckpt in JOBS:
        out = out_dir / f"{name}.json"
        if out.exists():
            print(f"skip {name}: exists", flush=True)
            continue
        cmd = [
            sys.executable, str(ROOT / "eval" / "p06_eval.py"),
            "--ckpts", f"{name}={ROOT / ckpt}",
            "--data", str(ROOT / "data" / "p06_retention"),
            "--limit", "300",
            "--out", str(out),
        ]
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        log_path = ROOT / f"runs_p06_eval_{name}.log"
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print(f"FAILED {name}; see {log_path}", flush=True)
            raise SystemExit(proc.returncode)
        print(f"done {name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
