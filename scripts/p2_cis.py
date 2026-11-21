"""Key Phase-2 numbers for the result file: k6 Wilson CIs, h6 retention,
the covariate correlation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p2_analyze import wilson  # noqa: E402

SEEDS = (31415, 27182, 16180)


def main() -> None:
    print("k6 CIs (500 rows per cell):")
    for s in SEEDS:
        for name in (f"base_s{s}", f"p2_h4_cpt_s{s}", f"p2_h6_cpt_s{s}"):
            d = json.loads((ROOT / f"runs/p2_eval/{name}.json")
                           .read_text(encoding="utf-8"))[name]
            c = int(round(d["k6"] * 500))
            lo, hi = wilson(c, 500)
            print(f"  {name:20s} k6 {c:3d}/500 = {d['k6']:.4f} "
                  f"[{lo:.4f}, {hi:.4f}]")
    print("\nh6/h4 retention per arm:")
    for s in SEEDS:
        for arm in ("h4", "h6"):
            d = json.loads((ROOT / f"runs/p2_eval/p2_{arm}_cpt_s{s}.json")
                           .read_text(encoding="utf-8"))[f"p2_{arm}_cpt_s{s}"]
            print(f"  p2_{arm}_cpt_s{s} retention {d['retention']}")
    a = json.loads((ROOT / "runs/p2_analysis.json").read_text(encoding="utf-8"))
    print("\ncovariate corr (base k8 vs d1 k6):", a["covariate_corr_k8_vs_d1"])
    print("family:", json.dumps(a["family"], indent=1))


if __name__ == "__main__":
    main()
