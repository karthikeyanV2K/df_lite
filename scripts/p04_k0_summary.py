"""Consolidate the P0.4 bare-prompt (k=0) evidence into one markdown summary.

Pulls together, all from the VAL split (never the test split):
  - per-k accuracy for the three k=0-inclusive arms
  - the pre-CPT base checkpoint and H6 controls on the same rows
  - the error taxonomy of the bare-prompt mode
  - the per-base breakdown

Usage:
  python scripts/p04_k0_summary.py
"""

from __future__ import annotations

import json
from pathlib import Path


def j(name: str) -> dict:
    p = Path(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    rows = []
    for tag, path in [
        ("base (pre-CPT)", "runs/p04_val_by_k_base_s1337.json"),
        ("H6 (no k=0 training)", "runs/p04_val_by_k_h6_s1337.json"),
        ("P0.4 s1337", "runs/p04_val_by_k_s1337.json"),
        ("P0.4 s2024", "runs/p04_val_by_k_s2024.json"),
        ("P0.4 s7", "runs/p04_val_by_k_s7.json"),
    ]:
        d = j(path)
        if not d:
            continue
        rows.append((tag, [d.get(str(k), {}).get("exact") for k in range(7)], d.get("aggregate_sampled")))

    print("| model | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | mixed |")
    print("|---|---|---|---|---|---|---|---|---|")
    for tag, curve, agg in rows:
        cells = " | ".join(f"{v:.3f}" if v is not None else "-" for v in curve)
        print(f"| {tag} | {cells} | {agg:.3f} |")

    print()
    p3 = [r for r in rows if r[0].startswith("P0.4")]
    if p3:
        k0 = [r[1][0] for r in p3]
        k1 = [r[1][1] for r in p3]
        k6 = [r[1][6] for r in p3]
        print(f"P0.4 mean k=0 {sum(k0) / len(k0):.3f}   mean k=1 {sum(k1) / len(k1):.3f}   "
              f"mean k=6 {sum(k6) / len(k6):.3f}")
        print(f"demo gain k=1 - k=0: " + ", ".join(f"{b - a:+.3f}" for a, b in zip(k0, k1))
              + f"  (mean {sum(b - a for a, b in zip(k0, k1)) / len(k0):+.3f})")

    mech = j("runs/p04_k0_mech_s1337.json")
    if mech:
        print("\nBare-prompt error taxonomy (P0.4 s1337, 400 val rows, k=0):")
        for k, v in sorted(mech["kinds"].items(), key=lambda kv: -kv[1]):
            print(f"  {k:<32} {v:>4}  {v / mech['n']:.3f}")
        print(f"  prediction widths: {mech['widths']}")
        print(f"  digit positions wrong: {dict(sorted(mech['pos_errors'].items()))}")

    base = j("runs/p04_k0_base_s1337.json")
    if base:
        print("\nBare-prompt accuracy by TRUE base (P0.4 s1337, val):")
        for k in ("0", "1", "2", "6"):
            if k not in base:
                continue
            bb = base[k]["by_base"]
            line = "  ".join(f"{b}:{v['exact']:.2f}" for b, v in bb.items())
            print(f"  k={k}: {line}")
        print(f"  k=0 feasible-base-count distribution: {base['0']['feasible_counts']}")


if __name__ == "__main__":
    main()
