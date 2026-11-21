"""Print the k=6 carry-2 cell table from whatever eval JSONs exist so far."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/p03_eval")
    print(f"{'model':<14}{'all':>7}{'c2=0':>8}{'c2>=1':>8}{'wrong':>8}{'zeros':>8}{'indist':>8}{'reten':>7}")
    for p in sorted(d.glob("*.json")):
        blob = json.loads(p.read_text(encoding="utf-8"))
        for name, m in blob.get("models", {}).items():
            r = m["results"]
            if "k6" not in r:
                continue
            nc = r["k6"]["n_carry2"]
            cor = r["k6"]["correct"]
            c0 = [c for c, n in zip(cor, nc) if n == 0]
            c1 = [c for c, n in zip(cor, nc) if n >= 1]
            g = lambda xs: (sum(xs) / len(xs)) if xs else float("nan")
            print(f"{name:<14}{r['k6']['exact']:>7.3f}{g(c0):>8.3f}{g(c1):>8.3f}"
                  f"{r.get('k6_wrong', {}).get('exact', float('nan')):>8.3f}"
                  f"{r.get('k6_zeros', {}).get('exact', float('nan')):>8.3f}"
                  f"{r.get('indist', {}).get('exact', float('nan')):>8.3f}"
                  f"{r.get('retention', {}).get('exact', float('nan')):>7.3f}")


if __name__ == "__main__":
    main()
