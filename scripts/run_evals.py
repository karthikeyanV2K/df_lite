"""Run the P0.3 and P0.4 evaluations, one JSON per checkpoint.

P0.3: A and B get the full condition set on their own data dir; H5, H6 and the
      frozen base checkpoints get k6 only (the cell table needs no other condition).
P0.4: the k=0-inclusive arms get the full set; H6 gets the k-curve; base gets k6.

Usage:
  python scripts/run_evals.py --phase p03
  python scripts/run_evals.py --phase p04
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = {
    1337: "kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt",
    2024: "kaggle/out_s2024/dflite/runs/observe1_xfer_s2024/ckpt.pt",
    7: "kaggle/out_s7/dflite/runs/observe1_xfer_s7/ckpt.pt",
}
SEEDS = [1337, 2024, 7]
K_CURVE = ["k0", "k1", "k2", "k3", "k4", "k5", "k6"]


def run(name: str, ckpt: str, data: str, out_dir: str, only: list[str] | None) -> None:
    out = ROOT / out_dir / f"{name}.json"
    if out.exists():
        print(f"skip {name}: {out} exists", flush=True)
        return
    cmd = [
        sys.executable, str(ROOT / "eval" / "p03_eval.py"),
        "--ckpts", f"{name}={ROOT / ckpt}",
        "--data", str(ROOT / data),
        "--out", str(out),
    ]
    if only:
        cmd += ["--only", *only]
    print(f"\n=== eval {name} ===", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def p03() -> None:
    out = "runs/p03_eval"
    for s in SEEDS:
        run(f"a_s{s}", f"runs/p03_a_s{s}/ckpt.pt", "data/p03_a_xfer", out, None)
        run(f"b_s{s}", f"runs/p03_b_s{s}/ckpt.pt", "data/p03_b_xfer", out, None)
        run(f"h5_s{s}", f"runs/h5_cpt_s{s}/ckpt.pt", "data/p03_a_xfer", out, ["k6"])
        run(f"h6_s{s}", f"runs/h6_cpt_s{s}/ckpt.pt", "data/p03_a_xfer", out, ["k6"])
        run(f"base_s{s}", BASE[s], "data/p03_a_xfer", out, ["k6"])


def p04() -> None:
    out = "runs/p04_eval"
    for s in SEEDS:
        run(f"p04_s{s}", f"runs/p04_cpt_s{s}/ckpt.pt", "data/p04_xfer", out, None)
        run(f"h6p04_s{s}", f"runs/h6_cpt_s{s}/ckpt.pt", "data/p04_xfer", out, K_CURVE)
        run(f"base_s{s}", BASE[s], "data/p04_xfer", out, ["k6"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["p03", "p04"], required=True)
    args = ap.parse_args()
    {"p03": p03, "p04": p04}[args.phase]()


if __name__ == "__main__":
    main()
