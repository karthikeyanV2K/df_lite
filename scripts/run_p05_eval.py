"""Run the P0.5 battery: 6 checkpoints x 2 row families x 17 conditions (resumable).

Each checkpoint is scored on rows from its own in-distribution policy: H5 on
data/p05_schema/test_h5 (<=2 carries), H6 on test_h6 (natural <=3 carries).

Usage:
  python scripts/run_p05_eval.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = [
    (f"h5_s{s}", f"runs/h5_cpt_s{s}/ckpt.pt", "h5") for s in (1337, 2024, 7)
] + [
    (f"h6_s{s}", f"runs/h6_cpt_s{s}/ckpt.pt", "h6") for s in (1337, 2024, 7)
]


def main() -> None:
    out_dir = ROOT / "runs" / "p05_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ckpt, family in JOBS:
        out = out_dir / f"{name}.json"
        if out.exists():
            print(f"skip {name}: exists", flush=True)
            continue
        cmd = [
            sys.executable, str(ROOT / "eval" / "p05_schema_eval.py"),
            "--ckpts", f"{name}={ROOT / ckpt}",
            "--data", str(ROOT / "data" / "p05_schema"),
            "--family", family,
            "--limit", "600",
            "--out", str(out),
        ]
        print(f"\n=== {name} ({family}) ===", flush=True)
        t0 = time.time()
        log_path = ROOT / f"runs_p05_eval_{name}.log"
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print(f"FAILED {name}; see {log_path}", flush=True)
            raise SystemExit(proc.returncode)
        print(f"done {name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
