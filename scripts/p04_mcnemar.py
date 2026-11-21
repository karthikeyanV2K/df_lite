"""
Paired McNemar tests for P0.4 on the fresh test rows (seed 31338).

Two comparisons, both paired by row (the same 500 test rows are scored under
each condition):

  1. P0.4 vs H6 at every k -- isolates the k=0-training intervention from row
     difficulty. H6 never saw a k=0 row; the k=0 cell is the decisive one.
  2. P0.4 k=1 vs k=0 -- the residual value of ONE demo, inside the same model
     (equal training exposure by construction).

Usage:
  python scripts/p04_mcnemar.py --eval_dir runs/p04_eval --out runs/p04_mcnemar.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def mcnemar(b: int, c: int) -> float:
    """Two-sided exact binomial p-value on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def load_models(eval_dir: Path) -> dict:
    models = {}
    for p in sorted(eval_dir.glob("*.json")):
        blob = json.loads(p.read_text(encoding="utf-8"))
        for name, m in blob.get("models", {}).items():
            models[name] = m["results"]
    return models


def paired(a: list, b: list) -> dict:
    """a = treatment (first arg), b = reference. b/c are discordant counts."""
    both = only_a = only_b = neither = 0
    for x, y in zip(a, b):
        if x and y:
            both += 1
        elif x:
            only_a += 1
        elif y:
            only_b += 1
        else:
            neither += 1
    n = len(a)
    return {
        "n": n,
        "both": both, "only_treatment": only_a, "only_reference": only_b, "neither": neither,
        "diff": round((sum(a) - sum(b)) / n, 4) if n else None,
        "mcnemar_p": mcnemar(only_a, only_b),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="runs/p04_eval")
    ap.add_argument("--out", default="runs/p04_mcnemar.json")
    args = ap.parse_args()

    models = load_models(Path(args.eval_dir))
    seeds = sorted({n.split("_")[-1] for n in models if n.startswith("p04_")})

    out: dict = {"p04_vs_h6_by_k": {}, "p04_k1_vs_k0": {}}

    print("=== P0.4 vs H6 on the same fresh rows (paired, per k) ===")
    for k in range(7):
        key = f"k{k}"
        out["p04_vs_h6_by_k"][key] = {}
        for s in seeds:
            a = models.get(f"p04_{s}", {}).get(key, {}).get("correct")
            b = models.get(f"h6p04_{s}", {}).get(key, {}).get("correct")
            if a is None or b is None:
                continue
            r = paired(a, b)
            out["p04_vs_h6_by_k"][key][s] = r
            print(f"  k={k} {s:<6} P0.4 {sum(a):>3}/{len(a)}  H6 {sum(b):>3}/{len(b)}  "
                  f"diff {r['diff']:+.3f}  b={r['only_treatment']:<3} c={r['only_reference']:<3} "
                  f"p={r['mcnemar_p']:.3g}")

    print("\n=== P0.4: one demo (k=1) vs none (k=0), same model, same rows ===")
    for s in seeds:
        a = models.get(f"p04_{s}", {}).get("k1", {}).get("correct")
        b = models.get(f"p04_{s}", {}).get("k0", {}).get("correct")
        if a is None or b is None:
            continue
        r = paired(a, b)
        out["p04_k1_vs_k0"][s] = r
        print(f"  {s:<6} k1 {sum(a):>3}/{len(a)}  k0 {sum(b):>3}/{len(b)}  "
              f"diff {r['diff']:+.3f}  b={r['only_treatment']:<3} c={r['only_reference']:<3} "
              f"p={r['mcnemar_p']:.3g}")

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
