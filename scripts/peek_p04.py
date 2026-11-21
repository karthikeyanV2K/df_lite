"""Print the P0.4 k-curve from whatever eval JSONs exist so far."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/p04_eval")
    print(f"{'model':<14}" + "".join(f"{'k' + str(k):>8}" for k in range(7))
          + f"{'wrong':>8}{'zeros':>8}{'indist':>8}{'reten':>7}")
    for p in sorted(d.glob("*.json")):
        blob = json.loads(p.read_text(encoding="utf-8"))
        for name, m in blob.get("models", {}).items():
            r = m["results"]
            if "k0" not in r:
                continue
            g = lambda k: r.get(k, {}).get("exact", float("nan"))
            print(f"{name:<14}" + "".join(f"{g('k' + str(k)):>8.3f}" for k in range(7))
                  + f"{g('k6_wrong'):>8.3f}{g('k6_zeros'):>8.3f}{g('indist'):>8.3f}{g('retention'):>7.3f}")


if __name__ == "__main__":
    main()
