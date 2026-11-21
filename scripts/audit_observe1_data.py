"""
Audit the OBSERVE-1 training data for the leak that would invalidate the result.

The whole experiment rests on one claim: base-10 training rows never contain a
carry chain deeper than 1, in either the query or the demos. The generator is
supposed to enforce that. This checks the file that was actually trained on,
not the generator's intent.

Also reports:
  - rows per base
  - carry distribution of queries
  - carry distribution of demo lines, per base
  - exact (a,b) overlap between the hard test set and the training set

Usage:
  python scripts/audit_observe1_data.py --dir data/observe1_xfer
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

DIGITS = "0123456789ABCDEF"


def carries(a: int, b: int, base: int, width: int) -> int:
    carry = n = 0
    for i in range(width):
        s = (a // (base ** i)) % base + (b // (base ** i)) % base + carry
        carry = 1 if s >= base else 0
        n += carry
    return n


def parse_line(line: str, base: int) -> tuple[int, int, int] | None:
    """Parse 'AAA+BBB=CCCC' using the row's recorded base."""
    if "=" not in line or "+" not in line:
        return None
    lhs, rhs = line.split("=", 1)
    if "+" not in lhs:
        return None
    x, y = lhs.split("+", 1)
    try:
        return int(x, base), int(y, base), int(rhs, base)
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default="data/observe1_xfer")
    ap.add_argument("--width", type=int, default=3)
    args = ap.parse_args()

    d = Path(args.dir)
    rows = [json.loads(l) for l in (d / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test = [json.loads(l) for l in (d / "test_k8" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"train rows {len(rows):,}   test rows {len(test):,}")

    per_base = Counter(r["meta"]["base"] for r in rows)
    print("\nrows per base:")
    for b in sorted(per_base):
        print(f"  base {b:>2}: {per_base[b]:>7,}")

    qcarry = defaultdict(Counter)
    dcarry = defaultdict(Counter)
    parse_fail = 0
    for r in rows:
        base = r["meta"]["base"]
        qcarry[base][carries(int(r["meta"]["a"]), int(r["meta"]["b"]), base, args.width)] += 1
        for line in r["prompt"].splitlines()[:-1]:  # drop the query line, which has no answer
            p = parse_line(line, base)
            if p is None:
                parse_fail += 1
                continue
            a, b, _ = p
            dcarry[base][carries(a, b, base, args.width)] += 1

    print("\nquery carry distribution (count of rows by chained carries):")
    for base in sorted(qcarry):
        dist = qcarry[base]
        print(f"  base {base:>2}: " + "  ".join(f"{c}:{dist[c]:,}" for c in sorted(dist)))

    print("\ndemo carry distribution (count of demo lines by chained carries):")
    for base in sorted(dcarry):
        dist = dcarry[base]
        print(f"  base {base:>2}: " + "  ".join(f"{c}:{dist[c]:,}" for c in sorted(dist)))

    print(f"\nunparseable/mismatched lines: {parse_fail}")

    bad_q = sum(v for c, v in qcarry[10].items() if c > 1)
    bad_d = sum(v for c, v in dcarry[10].items() if c > 1)
    print("\n=== LEAK CHECK (base 10 must be capped at 1 carry) ===")
    print(f"base-10 query rows with >1 carry: {bad_q}")
    print(f"base-10 demo lines with >1 carry: {bad_d}")
    print("PASS" if bad_q == 0 and bad_d == 0 else "FAIL — the deficit is contaminated")

    train_pairs = {(int(r["meta"]["a"]), int(r["meta"]["b"]), r["meta"]["base"]) for r in rows}
    overlap = sum(1 for r in test if (int(r["meta"]["a"]), int(r["meta"]["b"]), r["meta"]["base"]) in train_pairs)
    print(f"\nexact test pairs also in train: {overlap} / {len(test)}")


if __name__ == "__main__":
    main()
