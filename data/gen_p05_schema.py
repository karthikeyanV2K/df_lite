"""
P0.5 data: fresh in-distribution battery rows (no training rows).

Two row sets, base 10, 6 demos, fresh seed:

  test_h5   query and all 6 demos drawn with <=2 carried columns
            (the H5 curriculum's policy: the natural <=2 marginal)
  test_h6   query and all 6 demos drawn naturally (uniform triples, <=3 carries)

The battery itself rewrites demo blocks at eval time; this script only produces
the untouched query rows the battery is applied to. Nothing here is trained on.

Audit (must PASS before scoring):
  - policy respected per family (max carried column <= 2 / <= 3)
  - answer round-trip on every row
  - context fits
  - ZERO exact (a,b,c,base) overlap against the queries of ALL SIX CPT training
    sets (train + val) and against every split of data/p02_common

Usage:
  python data/gen_p05_schema.py --out_dir data/p05_schema --seed 20261118
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_h4 import make_row, parse_line, triple_with_carries, write_jsonl  # noqa: E402

TRAIN_SOURCES = [
    "h4_xfer", "h4b_xfer", "h6_xfer", "p03_a_xfer", "p03_b_xfer", "p04_xfer",
]


def query_triples_from(paths: list[Path]) -> set[tuple]:
    out = set()
    for p in paths:
        if not p.exists():
            raise SystemExit(f"missing source: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            m = json.loads(line)["meta"]
            out.add((m["a"], m["b"], m["c"], m["base"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/p05_schema")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--base", type=int, default=10)
    ap.add_argument("--block_size", type=int, default=128)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def sample(n: int, cap: int, rng: random.Random) -> list[dict]:
        rows = []
        for _ in range(n):
            demos = [triple_with_carries(args.base, args.width, rng, max_c=cap)
                     for _ in range(args.k)]
            a, b, c = triple_with_carries(args.base, args.width, rng, max_c=cap)
            rows.append(make_row(a, b, c, args.base, args.width, demos))
        return rows

    rng_h5 = random.Random(args.seed)
    rng_h6 = random.Random(args.seed + 1)
    sets = {"test_h5": sample(args.n, 2, rng_h5), "test_h6": sample(args.n, 3, rng_h6)}
    caps = {"test_h5": 2, "test_h6": 3}

    # ---- audits ----
    bad_roundtrip = 0
    for rows in sets.values():
        for r in rows:
            a, b, c, ans = parse_line(r["prompt"].splitlines()[-1] + r["answer"], args.base)
            if a + b + c != ans:
                bad_roundtrip += 1

    known = query_triples_from(
        [Path("data") / s / f for s in TRAIN_SOURCES for f in ("train.jsonl", "val.jsonl")]
    )
    p02 = Path("data/p02_common")
    known |= query_triples_from(sorted(p02.glob("test_k*/test.jsonl")))

    overlap = {
        name: sum(1 for r in rows
                  if (r["meta"]["a"], r["meta"]["b"], r["meta"]["c"], r["meta"]["base"]) in known)
        for name, rows in sets.items()
    }

    checks = {
        "base10": all(r["meta"]["base"] == args.base for rows in sets.values() for r in rows),
        "k6_demos": all(r["meta"]["n_demos"] == args.k for rows in sets.values() for r in rows),
        "policy_cap": all(r["meta"]["carries"] <= caps[name] for name, rows in sets.items() for r in rows),
        "demo_cap": all(max(r["meta"]["demo_carries"]) <= caps[name]
                        for name, rows in sets.items() for r in rows),
        "answer_roundtrip": bad_roundtrip == 0,
        "context_fits": max(len(r["prompt"]) for rows in sets.values() for r in rows) <= args.block_size,
        "no_known_overlap": all(v == 0 for v in overlap.values()),
    }

    report = {
        "seed": args.seed,
        "n_per_set": args.n,
        "k": args.k,
        "policy_cap": caps,
        "n_known_triples_checked": len(known),
        "overlap": overlap,
        "carry_histogram": {
            name: {str(c): sum(1 for r in rows if r["meta"]["carries"] == c) for c in range(4)}
            for name, rows in sets.items()
        },
        "demo_carry_histogram": {
            name: {str(c): sum(r["meta"]["demo_carries"].count(c) for r in rows) for c in range(4)}
            for name, rows in sets.items()
        },
        "max_prompt_len": max(len(r["prompt"]) for rows in sets.values() for r in rows),
        "checks": checks,
        "PASS": all(checks.values()),
    }

    for name, rows in sets.items():
        write_jsonl(out / name / "test.jsonl", rows)

    meta = {
        "purpose": "P0.5 battery rows (eval only, no training)",
        "test_base": args.base,
        "width": args.width,
        "k_demos": args.k,
        "n_test": args.n,
        "seed": args.seed,
        "audit": report,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["PASS"]:
        raise SystemExit("AUDIT FAILED - do not score models on this set")


if __name__ == "__main__":
    main()
