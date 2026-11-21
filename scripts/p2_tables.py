"""Print the full Phase-2 read table (all 11 cells x 9 checkpoints)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (31415, 27182, 16180)
CELLS = ["k0", "k1", "k2", "k3", "k4", "k5", "k6",
         "k6_wrong", "k6_capped", "k6_zeros", "indist", "retention"]


def main() -> None:
    header = f"{'checkpoint':22s} " + " ".join(f"{c:>8s}" for c in CELLS)
    print(header)
    print("-" * len(header))
    for s in SEEDS:
        for name in (f"base_s{s}", f"p2_h4_cpt_s{s}", f"p2_h6_cpt_s{s}"):
            d = json.loads((ROOT / f"runs/p2_eval/{name}.json")
                           .read_text(encoding="utf-8"))[name]
            row = " ".join(f"{d.get(c, float('nan')):8.3f}" for c in CELLS)
            print(f"{name:22s} {row}")
        print()


if __name__ == "__main__":
    main()
