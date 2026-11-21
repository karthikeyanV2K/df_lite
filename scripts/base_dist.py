"""Base distribution of the pre-CPT (OBSERVE-1) replay stream vs the CPT rows."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def show(path: Path, label: str) -> None:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    c = Counter(r["meta"]["base"] for r in rows)
    n = len(rows)
    print(f"{label:<28} n={n}")
    print("   " + "  ".join(f"{b}:{c[b] / n:.3f}" for b in sorted(c)))


def main() -> None:
    show(Path("data/observe1_xfer/train.jsonl"), "REPLAY (pre-CPT prior)")
    show(Path("data/p04_xfer/train.jsonl"), "P0.4 CPT rows (3-operand)")
    show(Path("data/h6_xfer/train.jsonl"), "H6 CPT rows (3-operand)")


if __name__ == "__main__":
    main()
