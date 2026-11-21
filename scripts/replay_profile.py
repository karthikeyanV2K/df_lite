"""Describe the OBSERVE-1 replay stream: arity, demo count, and bare-prompt share.

The CPT mix is 25% new 3-operand rows + 75% replay. If the replay contains
bare (k=0) 2-operand prompts, then the bare-prompt format is supervised by two
different tasks at once, and the 3-operand bare-prompt share of each batch is
much smaller than the 1/7 of CPT rows suggests.

Usage:
  python scripts/replay_profile.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def profile(path: Path, label: str) -> None:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ks = Counter()
    arity = Counter()
    carries = Counter()
    for r in rows:
        m = r["meta"]
        ks[m.get("n_demos", -1)] += 1
        arity[len(r["prompt"].splitlines()[-1].split("=")[0].split("+"))] += 1
        carries[m.get("carries", -1)] += 1
    n = len(rows)
    bare = ks.get(0, 0)
    print(f"--- {label}: {path}  n={n}")
    print(f"    demo-count (k) distribution: {dict(sorted(ks.items()))}")
    print(f"    operand arity of the query: {dict(sorted(arity.items()))}")
    print(f"    carry-count distribution: {dict(sorted(carries.items()))}")
    print(f"    bare (k=0) rows: {bare} = {bare / n:.3f}")


def main() -> None:
    profile(Path("data/observe1_xfer/train.jsonl"), "REPLAY (75% of every CPT batch)")
    profile(Path("data/p04_xfer/train.jsonl"), "P0.4 CPT rows (25% of every batch)")
    # effective per-batch composition of P0.4
    replay = [json.loads(l) for l in Path("data/observe1_xfer/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    p04 = [json.loads(l) for l in Path("data/p04_xfer/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    r_bare = sum(1 for r in replay if r["meta"].get("n_demos", -1) == 0) / len(replay)
    p3_bare = sum(1 for r in p04 if r["meta"].get("n_demos", -1) == 0) / len(p04)
    p3_one = sum(1 for r in p04 if r["meta"].get("n_demos", -1) == 1) / len(p04)
    print("\n--- effective batch composition (replay_frac = 0.75)")
    print(f"    bare-prompt rows, 2-operand replay : {0.75 * r_bare:.4f} of the batch")
    print(f"    bare-prompt rows, 3-operand CPT    : {0.25 * p3_bare:.4f} of the batch")
    print(f"    k=1 rows,      3-operand CPT       : {0.25 * p3_one:.4f} of the batch")
    print(f"    bare-prompt total (both tasks)      : {0.75 * r_bare + 0.25 * p3_bare:.4f} of the batch")
    print(f"    of which 3-operand                  : {0.25 * p3_bare / (0.75 * r_bare + 0.25 * p3_bare):.4f}")


if __name__ == "__main__":
    main()
