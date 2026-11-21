"""
P0.2 data: the fresh common ladder test set.

One shared test set for the whole depth-distance ladder: base 10, all 3 columns
carry (query AND demos), k = 0..6 demos, 2,000 rows per k, fresh seed. Every
checkpoint in the P0.2 re-score is evaluated on the same first 500 rows of each
split, so all comparisons are paired by row.

This script only generates TEST rows - no training data. It reuses
gen_p03.standard_test (which reuses gen_h4.make_row), so the row format is
identical to every prior experiment in this family.

Audits (must PASS before any model is scored):
  - every row is base 10 with all 3 columns carrying, demos included
  - answer round-trip on every row
  - max prompt length <= block size
  - ZERO exact (a,b,c,base) overlap against the query triples of ALL SIX CPT
    training sets (h4_xfer, h4b_xfer, h6_xfer, p03_a_xfer, p03_b_xfer,
    p04_xfer) - their train and val splits
  - ZERO overlap of the DEMO triples as well (strictly stronger than the
    original query-only audit)
  - rows that collide are RE-DRAWN (rejection sampling), not accepted and not
    allowed to fail the set: the seed, the row count and the row policy are
    unchanged, and the criterion is satisfied by construction and then
    re-verified. Nothing is written unless every audit passes.
  - test_indist (6 demos, same family, independent RNG stream) is written
    because eval/p03_eval.py loads it unconditionally; it is not part of the
    registered read

Usage:
  python data/gen_p02_common.py --out_dir data/p02_common --test_seed 20261117
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_h4 import parse_line, write_jsonl  # noqa: E402
from gen_p03 import standard_test  # noqa: E402

# Every CPT training set whose queries could contaminate the common test set.
TRAIN_SOURCES = [
    "h4_xfer",      # H4  (<=1 carry)
    "h4b_xfer",     # H5  (<=2 carries)
    "h6_xfer",      # H6  (natural <=3 carries)
    "p03_a_xfer",   # P0.3 arm A
    "p03_b_xfer",   # P0.3 arm B
    "p04_xfer",     # P0.4 (k=0-inclusive H6 curriculum)
]


def query_triples(paths: list[Path]) -> set[tuple]:
    out = set()
    for p in paths:
        if not p.exists():
            raise SystemExit(f"missing train source: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            m = json.loads(line)["meta"]
            out.add((m["a"], m["b"], m["c"], m["base"]))
    return out


def row_triples(row: dict, base: int) -> list[tuple]:
    """Every (a,b,c,base) triple in a row: the query first, then the demos."""
    m = row["meta"]
    out = [(m["a"], m["b"], m["c"], m["base"])]
    for line in row["prompt"].splitlines()[:-1]:
        a, b, c, _ans = parse_line(line, base)
        out.append((a, b, c, base))
    return out


def clean_standard_test(n: int, k: int, width: int, rng: random.Random,
                        base: int, train_triples: set[tuple],
                        max_rejects: int = 200_000) -> tuple[list[dict], int]:
    """standard_test with per-row rejection of training-set collisions.

    The freshness criterion is "zero (a,b,c,base) overlap with any training
    row". A plain draw can violate it by chance (P2's seed 20261202 produced 3
    collisions in 14,000 rows), which used to fail the whole set. Instead of
    changing the registered seed, the colliding row is re-drawn: the seed, the
    row count and the row policy are unchanged, and the criterion is satisfied
    BY CONSTRUCTION and then re-verified.

    A row is rejected if its QUERY triple or any of its DEMO triples appears in
    a training set. The demo check is strictly stronger than the original
    query-only audit.
    """
    rows: list[dict] = []
    rejected = 0
    while len(rows) < n:
        row = standard_test(1, k, width, rng, base)[0]
        if any(t in train_triples for t in row_triples(row, base)):
            rejected += 1
            if rejected > max_rejects:
                raise SystemExit(
                    f"too many rejected rows at k={k} ({rejected}); the training "
                    "sets cover too much of the space for this seed")
            continue
        rows.append(row)
    return rows, rejected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/p02_common")
    ap.add_argument("--test_seed", type=int, required=True)
    ap.add_argument("--n_test", type=int, default=2_000)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--base", type=int, default=10)
    ap.add_argument("--block_size", type=int, default=128)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    test_rng = random.Random(args.test_seed)
    indist_rng = random.Random(args.test_seed + 1)

    # The training triples are needed BEFORE the rows are drawn, so the rows can
    # be rejected on collision. (Before, the overlap was only measured after the
    # fact, which failed the whole set on a 3-in-14,000 chance collision.)
    train_triples = query_triples(
        [Path("data") / s / f for s in TRAIN_SOURCES for f in ("train.jsonl", "val.jsonl")]
    )

    tests: dict[int, list[dict]] = {}
    indist: list[dict] = []
    rejected: dict[str, int] = {}
    for k in range(7):
        rows, rej = clean_standard_test(args.n_test, k, args.width, test_rng,
                                        args.base, train_triples)
        tests[k] = rows
        rejected[f"test_k{k}"] = rej
    indist, rej = clean_standard_test(args.n_test, 6, args.width, indist_rng,
                                      args.base, train_triples)
    rejected["test_indist"] = rej

    # ---- audits ----
    all_rows = [r for rows in tests.values() for r in rows] + indist
    bad_roundtrip = 0
    for r in all_rows:
        a, b, c, ans = parse_line(r["prompt"].splitlines()[-1] + r["answer"],
                                  r["meta"]["base"])
        if a + b + c != ans:
            bad_roundtrip += 1

    def all_carry(rows: list[dict]) -> bool:
        return all(r["meta"]["carries"] == args.width for r in rows) and all(
            all(dc == args.width for dc in r["meta"]["demo_carries"])
            for r in rows if r["meta"]["demo_carries"]
        )

    checks = {
        "base10": all(r["meta"]["base"] == args.base for r in all_rows),
        "query_all_carry": all(all_carry(rows) for rows in tests.values()),
        "demos_all_carry": all(
            all(dc == args.width for dc in r["meta"]["demo_carries"])
            for k, rows in tests.items() if k > 0 for r in rows
        ),
        "answer_roundtrip": bad_roundtrip == 0,
        "context_fits": max(len(r["prompt"]) for r in all_rows) <= args.block_size,
    }

    overlap = {
        f"test_k{k}": sum(1 for r in rows
                          if (r["meta"]["a"], r["meta"]["b"], r["meta"]["c"],
                              r["meta"]["base"]) in train_triples)
        for k, rows in tests.items()
    }
    demo_overlap = {
        f"test_k{k}": sum(
            1 for r in rows
            for t in row_triples(r, args.base)[1:]
            if t in train_triples)
        for k, rows in tests.items()
    }
    demo_overlap["test_indist"] = sum(
        1 for r in indist for t in row_triples(r, args.base)[1:]
        if t in train_triples)
    checks["no_train_overlap"] = all(v == 0 for v in overlap.values())
    checks["no_demo_overlap"] = all(v == 0 for v in demo_overlap.values())

    report = {
        "n_per_k": args.n_test,
        "ks": sorted(tests),
        "test_seed": args.test_seed,
        "train_sources_checked": TRAIN_SOURCES,
        "n_train_triples_checked": len(train_triples),
        "query_overlap_vs_train": overlap,
        "demo_overlap_vs_train": demo_overlap,
        "rows_rejected_for_collision": rejected,
        "max_prompt_len": max(len(r["prompt"]) for r in all_rows),
        "checks": checks,
        "PASS": all(checks.values()),
    }

    if not report["PASS"]:
        print(json.dumps(report, indent=2))
        raise SystemExit("AUDIT FAILED - nothing was written; do not score models on this set")

    # Only now is anything written. A failed audit leaves no files behind, so a
    # stale set can never be mistaken for a fresh one.
    for k, rows in tests.items():
        write_jsonl(out / f"test_k{k}" / "test.jsonl", rows)
    write_jsonl(out / "test_indist" / "test.jsonl", indist)

    meta = {
        "purpose": "P0.2 common ladder test set (no training rows)",
        "test_base": args.base,
        "width": args.width,
        "answer_width": args.width + 1,
        "ks_test": sorted(tests),
        "n_test": args.n_test,
        "test_seed": args.test_seed,
        "policy": "query and demos all 3 columns carry, base 10",
        "audit": report,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["PASS"]:
        raise SystemExit("AUDIT FAILED - do not score models on this set")


if __name__ == "__main__":
    main()
