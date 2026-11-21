"""
P0.5c data: headroom-controlled geometry rows (eval only, no training).

Two demo counts, k in {4, 5}, 600 fresh query rows each, for the two P0.5
families:

  h5   query and all demos drawn with <=2 carried columns
  h6   query and all demos drawn naturally (uniform triples, <=3 carries)

Every query triple is unique across the whole battery and has ZERO exact
(a,b,c,base) overlap against the queries of ALL SIX CPT training sets
(train+val), every split of data/p02_common, both P0.5 row sets, and all
eight P0.5b row sets.

The geometry manipulations happen at eval time; this script only builds the
untouched k-demo prompts (demo line 16 chars, '=' at index 11).

Usage:
  python data/gen_p05c.py --out_dir data/p05c_geom --seed 20261120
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
P05_SOURCES = ["data/p05_schema/test_h5/test.jsonl",
               "data/p05_schema/test_h6/test.jsonl"]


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
    ap.add_argument("--out_dir", default="data/p05c_geom")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--ks", type=int, nargs="+", default=[4, 5])
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--base", type=int, default=10)
    ap.add_argument("--block_size", type=int, default=128)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    known = query_triples_from(
        [Path("data") / s / f for s in TRAIN_SOURCES for f in ("train.jsonl", "val.jsonl")]
    )
    p02 = Path("data/p02_common")
    known |= query_triples_from(sorted(p02.glob("test_k*/test.jsonl")))
    known |= query_triples_from([Path(p) for p in P05_SOURCES])
    known |= query_triples_from(sorted(Path("data/p05b_geom").glob("*/test.jsonl")))

    families = {"h5": 2, "h6": 3}
    used: set[tuple] = set()
    sets: dict[str, list[dict]] = {}
    report_cells: dict[str, dict] = {}

    for fam, cap in families.items():
        for k in args.ks:
            rng = random.Random(args.seed + (0 if fam == "h5" else 1000) + 10 * k)
            rows = []
            attempts = 0
            while len(rows) < args.n:
                attempts += 1
                if attempts > 200_000:
                    raise SystemExit(f"could not sample {fam} k={k}")
                a, b, c = triple_with_carries(args.base, args.width, rng, max_c=cap)
                key = (a, b, c, args.base)
                if key in known or key in used:
                    continue
                used.add(key)
                demos = [triple_with_carries(args.base, args.width, rng, max_c=cap)
                         for _ in range(k)]
                rows.append(make_row(a, b, c, args.base, args.width, demos))
            name = f"{fam}_k{k}"
            sets[name] = rows
            report_cells[name] = {
                "family": fam,
                "k": k,
                "policy_cap": cap,
                "n": len(rows),
                "attempts": attempts,
                "carry_histogram": {str(c): sum(1 for r in rows if r["meta"]["carries"] == c)
                                    for c in range(4)},
                "demo_carry_total": {str(c): sum(r["meta"]["demo_carries"].count(c) for r in rows)
                                     for c in range(4)},
                "max_prompt_len": max(len(r["prompt"]) for r in rows),
            }

    # ---- audits ----
    bad_roundtrip = 0
    for rows in sets.values():
        for r in rows:
            a, b, c, ans = parse_line(r["prompt"].splitlines()[-1] + r["answer"], args.base)
            if a + b + c != ans:
                bad_roundtrip += 1

    overlap = {
        name: sum(1 for r in rows
                  if (r["meta"]["a"], r["meta"]["b"], r["meta"]["c"], r["meta"]["base"]) in known)
        for name, rows in sets.items()
    }

    checks = {
        "base10": all(r["meta"]["base"] == args.base
                      for rows in sets.values() for r in rows),
        "k_matches_cell": all(r["meta"]["n_demos"] == report_cells[name]["k"]
                              for name, rows in sets.items() for r in rows),
        "policy_cap": all(r["meta"]["carries"] <= report_cells[name]["policy_cap"]
                          for name, rows in sets.items() for r in rows),
        "demo_cap": all(max(r["meta"]["demo_carries"]) <= report_cells[name]["policy_cap"]
                        for name, rows in sets.items() for r in rows),
        "answer_roundtrip": bad_roundtrip == 0,
        "context_fits": max(len(r["prompt"]) for rows in sets.values() for r in rows)
                        <= args.block_size,
        "no_known_overlap": all(v == 0 for v in overlap.values()),
        "unique_queries_across_battery": len(used) == sum(len(r) for r in sets.values()),
        "fresh_query_count": len({(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"],
                                  r["meta"]["base"])
                                 for rows in sets.values() for r in rows}),
    }

    report = {
        "seed": args.seed,
        "n_per_cell": args.n,
        "ks": args.ks,
        "width": args.width,
        "base": args.base,
        "families": families,
        "n_known_triples_checked": len(known),
        "cells": report_cells,
        "overlap": overlap,
        "max_prompt_len": max(len(r["prompt"]) for rows in sets.values() for r in rows),
        "checks": checks,
        "PASS": all(v is True for k, v in checks.items()
                    if k not in ("fresh_query_count",)),
    }

    for name, rows in sets.items():
        write_jsonl(out / name / "test.jsonl", rows)

    meta = {
        "purpose": "P0.5c headroom-controlled geometry rows (eval only, no training)",
        "test_base": args.base,
        "width": args.width,
        "ks": args.ks,
        "n_per_cell": args.n,
        "seed": args.seed,
        "audit": report,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["PASS"]:
        raise SystemExit("AUDIT FAILED - do not score models on this set")


if __name__ == "__main__":
    main()
