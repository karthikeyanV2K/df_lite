"""
Cheap baselines for STRUCTURE-1.

1. exact lookup: memorize (a,b)->sum; 0% on unseen pairs by construction.
2. 1-NN in (a,b) space: predict the sum of the nearest training pair.
3. digit table: learn (position, digit_a, digit_b, carry_in) -> (out_digit, carry_out)
   from training; fall back to the most common output for unseen keys.

The neural model must beat 1-NN by >=20 points to pass the gate.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def knn_accuracy(train: list[dict], test: list[dict], chunk: int = 128) -> float:
    tr = np.array([[r["meta"]["a"], r["meta"]["b"]] for r in train], dtype=np.int64)
    tr_sum = np.array([r["meta"]["a"] + r["meta"]["b"] for r in train], dtype=np.int64)
    te = np.array([[r["meta"]["a"], r["meta"]["b"]] for r in test], dtype=np.int64)
    te_sum = np.array([r["meta"]["a"] + r["meta"]["b"] for r in test], dtype=np.int64)
    correct = 0
    for start in range(0, len(te), chunk):
        block = te[start : start + chunk]
        d = ((block[:, None, :] - tr[None, :, :]) ** 2).sum(-1)
        idx = d.argmin(axis=1)
        correct += int((tr_sum[idx] == te_sum[start : start + chunk]).sum())
    return correct / max(1, len(te))


def digit_table_accuracy(train: list[dict], test: list[dict]) -> float:
    table: dict[tuple[int, int, int, int], Counter] = defaultdict(Counter)

    def add_digits(a: int, b: int, width: int) -> None:
        carry = 0
        for pos in range(width):
            da = (a // (10**pos)) % 10
            db = (b // (10**pos)) % 10
            s = da + db + carry
            table[(pos, da, db, carry)][s % 10] += 1
            carry = 1 if s >= 10 else 0

    for row in train:
        add_digits(row["meta"]["a"], row["meta"]["b"], row["meta"]["width"])

    # fallback: most common output for a seen (da, db) pair, ignoring position/carry
    by_pair: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for (pos, da, db, carry), counter in table.items():
        by_pair[(da, db)].update(counter)

    correct = 0
    for row in test:
        a, b, width = row["meta"]["a"], row["meta"]["b"], row["meta"]["width"]
        target = a + b
        carry = 0
        out_digits = []
        for pos in range(width):
            da = (a // (10**pos)) % 10
            db = (b // (10**pos)) % 10
            key = (pos, da, db, carry)
            if key in table:
                digit = table[key].most_common(1)[0][0]
            elif (da, db) in by_pair:
                digit = by_pair[(da, db)].most_common(1)[0][0]
            else:
                digit = 0
            out_digits.append(digit)
            s = da + db + carry
            carry = 1 if s >= 10 else 0
        pred = 0
        for pos, digit in enumerate(out_digits):
            pred += digit * (10**pos)
        correct += int(pred == target)
    return correct / max(1, len(test))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--out", type=str, default=None, help="append results to this JSON file")
    args = ap.parse_args()
    d = Path(args.data)
    train = load(d / "train.jsonl")
    test = load(d / "test.jsonl")[: args.limit]
    width = test[0]["meta"]["width"] if test else 3
    knn = knn_accuracy(train, test)
    table = digit_table_accuracy(train, test)
    print(f"split={d.name} train={len(train)} test={len(test)} width={width}")
    print(f"knn_1nn_exact={knn:.4f}")
    print(f"digit_table_exact={table:.4f}")

    if args.out:
        out_path = Path(args.out)
        data = {}
        if out_path.exists():
            data = json.loads(out_path.read_text(encoding="utf-8"))
        data[d.name] = {"knn_1nn": round(knn, 4), "digit_table": round(table, 4), "train": len(train), "test": len(test)}
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
