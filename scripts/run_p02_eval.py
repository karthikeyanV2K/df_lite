"""Run the P0.2 common-set evaluation, one JSON per checkpoint (resumable).

Scores 15 checkpoints on the SAME first 500 rows of each k split of
data/p02_common: the three original H4 checkpoints (3,000 steps), the three new
budget-matched H4 arms (5,000 steps), H5, H6, and the three pre-CPT base
checkpoints. Conditions: k0..k6 + indist (wrong/zeros/retention are not part of
the P0.2 registered read).

Usage:
  python scripts/run_p02_eval.py
"""

from __future__ import annotations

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
# eval-name -> checkpoint path
MODELS = {}
for s in (1337, 2024, 7):
    MODELS[f"h4_s{s}"] = f"runs/h4_cpt_s{s}/ckpt.pt"
    MODELS[f"p02_h45k_s{s}"] = f"runs/p02_h45k_s{s}/ckpt.pt"
    MODELS[f"h5_s{s}"] = f"runs/h5_cpt_s{s}/ckpt.pt"
    MODELS[f"h6_s{s}"] = f"runs/h6_cpt_s{s}/ckpt.pt"
    MODELS[f"base_s{s}"] = BASE[s]


def main() -> None:
    out_dir = ROOT / "runs" / "p02_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    only = ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "indist"]

    for name, ckpt in MODELS.items():
        out = out_dir / f"{name}.json"
        if out.exists():
            print(f"skip {name}: {out.name} exists", flush=True)
            continue
        cmd = [
            sys.executable, str(ROOT / "eval" / "p03_eval.py"),
            "--ckpts", f"{name}={ROOT / ckpt}",
            "--data", str(ROOT / "data" / "p02_common"),
            "--limit", "500",
            "--only", *only,
            "--out", str(out),
        ]
        print(f"\n=== eval {name} ===", flush=True)
        t0 = time.time()
        log_path = ROOT / f"runs_p02_eval_{name}.log"
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print(f"FAILED {name}; see {log_path}", flush=True)
            raise SystemExit(proc.returncode)
        print(f"done {name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
