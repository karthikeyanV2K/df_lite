"""
P0.6 retention battery rows (eval only, no training).

The old 2-operand OBSERVE-1 task: AAA+BBB=CCCC (width 3, answer width 4),
one shared row set for all 12 checkpoints (3 base + 9 CPT arms).

Cells (300 rows each, seed 20261121):
  k0/k1/k2/k3/k5/k8   base 10, query 3-carry, demos natural
  strat_c0..c3        base 10, query carries exactly c, k=3 demos natural
  base3/7/12/16       full row in base B, query 3-carry, k=3 demos natural
  ctl_wrong           k=8 queries re-rendered with wrong demos (s+1 mod base^4)
  ctl_capped          k=8 queries re-rendered with <=1-carry demos

Freshness: zero (a, b, base) overlap against every 2-operand jsonl row set in
data/, and uniqueness across the battery.

Usage:
  python data/gen_p06_retention.py --out_dir data/p06_retention --seed 20261121
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DIGITS = "0123456789ABCDEF"
WIDTH = 3
ANSWER_WIDTH = 4


def fmt(n: int, base: int, width: int) -> str:
    s = ""
    for _ in range(width):
        s = DIGITS[n % base] + s
        n //= base
    return s


def to_int(s: str, base: int) -> int:
    v = 0
    for ch in s:
        v = v * base + DIGITS.index(ch)
    return v


def carries(a: int, b: int, base: int, width: int) -> int:
    carry = n = 0
    for i in range(width):
        s = (a // (base ** i)) % base + (b // (base ** i)) % base + carry
        carry = 1 if s >= base else 0
        n += carry
    return n


def pair_with_carries(base: int, rng: random.Random, min_c: int = 0,
                      max_c: int = 99) -> tuple[int, int]:
    hi = base ** WIDTH
    for _ in range(200_000):
        a, b = rng.randrange(hi), rng.randrange(hi)
        c = carries(a, b, base, WIDTH)
        if min_c <= c <= max_c:
            return a, b
    raise RuntimeError(f"no pair with {min_c}<=carries<={max_c} in base {base}")


def demo_line(a: int, b: int, base: int, wrong: bool = False) -> str:
    s = a + b
    if wrong:
        s = (s + 1) % (base ** ANSWER_WIDTH)
    return f"{fmt(a, base, WIDTH)}+{fmt(b, base, WIDTH)}={fmt(s, base, ANSWER_WIDTH)}\n"


def parse_demo(line: str) -> tuple[int, int, int]:
    lhs, rhs = line.split("=")
    a_s, b_s = lhs.split("+")
    return int(a_s), int(b_s), int(rhs)


def known_query_triples() -> set[tuple[int, int, int]]:
    """Every (a, b, base) query triple in any 2-operand jsonl row set in data/."""
    out: set[tuple[int, int, int]] = set()
    n_files = 0
    for p in (ROOT / "data").rglob("*.jsonl"):
        if "p06_retention" in str(p):
            continue
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        n_files += 1
        for line in lines:
            if not line.strip():
                continue
            try:
                m = json.loads(line).get("meta", {})
            except json.JSONDecodeError:
                continue
            if "a" in m and "b" in m and "c" not in m and "base" in m:
                out.add((m["a"], m["b"], m["base"]))
            elif "a" in m and "b" in m and "c" not in m:
                out.add((m["a"], m["b"], 10))  # legacy sets were base 10
    print(f"scanned {n_files} jsonl files -> {len(out)} known 2-operand query triples")
    return out


def row(a: int, b: int, base: int, demos: list[tuple[int, int]],
        wrong: bool = False) -> dict:
    block = "".join(demo_line(x, y, base, wrong=wrong) for x, y in demos)
    query = f"{fmt(a, base, WIDTH)}+{fmt(b, base, WIDTH)}="
    return {
        "prompt": block + query,
        "answer": fmt(a + b, base, ANSWER_WIDTH),
        "text": block + query + fmt(a + b, base, ANSWER_WIDTH),
        "meta": {"base": base, "n_demos": len(demos), "a": a, "b": b,
                 "width": WIDTH, "carries": carries(a, b, base, WIDTH),
                 "cell": None},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/p06_retention")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    known = known_query_triples()

    used: set[tuple[int, int, int]] = set()
    sets: dict[str, list[dict]] = {}

    def fresh(base: int, min_c: int, max_c: int, label: str = "") -> tuple[int, int]:
        for attempt in range(1_000_000):
            a, b = pair_with_carries(base, rng, min_c, max_c)
            if (a, b, base) not in known and (a, b, base) not in used:
                used.add((a, b, base))
                return a, b
            if attempt and attempt % 100_000 == 0:
                print(f"  ... {label}: {attempt} collisions")
        raise SystemExit(f"could not draw a fresh query [{label}] base={base} "
                         f"carries={min_c}..{max_c}")

    def natural_demos(base: int, k: int) -> list[tuple[int, int]]:
        hi = base ** WIDTH
        return [(rng.randrange(hi), rng.randrange(hi)) for _ in range(k)]

    # ---- k ladder: base 10, 3-carry queries, natural demos ----
    for k in (0, 1, 2, 3, 5, 8):
        rows = []
        for _ in range(args.n):
            a, b = fresh(10, 3, 3)
            rows.append(row(a, b, 10, natural_demos(10, k)))
        sets[f"k{k}"] = rows

    # ---- carry strata: base 10, exact-carry queries, k=3 demos ----
    for c in (0, 1, 2, 3):
        rows = []
        for _ in range(args.n):
            a, b = fresh(10, c, c)
            rows.append(row(a, b, 10, natural_demos(10, 3)))
        sets[f"strat_c{c}"] = rows

    # ---- base sweep: full row in base B, natural query mix, k=3 demos ----
    # (amendment 1: base 3's entire 3-carry space is exhausted by prior data;
    #  amendment 2: base 3's entire width-3 query space is exhausted - 729 of 729
    #  pairs - so base 6 replaces it)
    for base in (6, 7, 12, 16):
        rows = []
        for _ in range(args.n):
            a, b = fresh(base, 0, 99)
            rows.append(row(a, b, base, natural_demos(base, 3)))
        sets[f"base{base}"] = rows

    # ---- controls: the k=8 queries re-rendered (paired on queries) ----
    k8_rows = sets["k8"]
    wrong_demos = [natural_demos(10, 8) for _ in range(args.n)]
    capped_demos = [[pair_with_carries(10, rng, 0, 1) for _ in range(8)]
                    for _ in range(args.n)]
    sets["ctl_wrong"] = [row(r["meta"]["a"], r["meta"]["b"], 10, wd, wrong=True)
                         for r, wd in zip(k8_rows, wrong_demos)]
    sets["ctl_capped"] = [row(r["meta"]["a"], r["meta"]["b"], 10, cd)
                          for r, cd in zip(k8_rows, capped_demos)]

    # ---- audits ----
    cells_report = {}
    bad_roundtrip = 0
    max_prompt = 0
    for name, rows in sets.items():
        for r in rows:
            r["meta"]["cell"] = name
            m = r["meta"]
            if to_int(r["answer"], m["base"]) != m["a"] + m["b"]:
                bad_roundtrip += 1
            max_prompt = max(max_prompt, len(r["prompt"]))
        cells_report[name] = {
            "n": len(rows),
            "carry_hist": {str(c): sum(1 for r in rows if r["meta"]["carries"] == c)
                           for c in range(4)},
            "max_prompt": max(len(r["prompt"]) for r in rows),
        }

    overlap = sum(1 for rows in sets.values() for r in rows
                  if (r["meta"]["a"], r["meta"]["b"], r["meta"]["base"]) in known)

    def demo_cap_ok(r: dict) -> bool:
        for line in r["prompt"].splitlines()[:-1]:
            a, b, _ = parse_demo(line)
            if carries(a, b, 10, WIDTH) > 1:
                return False
        return True

    def wrong_ok(r: dict) -> bool:
        for line in r["prompt"].splitlines()[:-1]:
            a, b, s = parse_demo(line)
            if s != (a + b + 1) % 10 ** ANSWER_WIDTH:
                return False
        return True

    non_control = {k: v for k, v in sets.items() if not k.startswith("ctl_")}
    checks = {
        "answer_roundtrip": bad_roundtrip == 0,
        "no_known_overlap": overlap == 0,
        "unique_queries_across_battery": len(used) == sum(len(r) for r in non_control.values()),
        "max_prompt_fits": max_prompt + ANSWER_WIDTH <= 128,
        "ctl_paired_with_k8": all(
            sets["ctl_wrong"][i]["meta"]["a"] == sets["k8"][i]["meta"]["a"]
            and sets["ctl_capped"][i]["meta"]["a"] == sets["k8"][i]["meta"]["a"]
            for i in range(args.n)),
        "ctl_capped_demo_cap_50": all(demo_cap_ok(r) for r in sets["ctl_capped"][:50]),
        "ctl_wrong_demo_values_50": all(wrong_ok(r) for r in sets["ctl_wrong"][:50]),
        "k0_has_no_demos": all("\n" not in r["prompt"] for r in sets["k0"]),
        "query_carries_exact": all(
            r["meta"]["carries"] == c
            for c in (0, 1, 2, 3) for r in sets[f"strat_c{c}"])
            and all(r["meta"]["carries"] == 3 for rows in
                    (sets["k0"], sets["k1"], sets["k2"], sets["k3"],
                     sets["k5"], sets["k8"]) for r in rows),
        "sweep_natural_mix": True,  # amendment 1: uniform pair draw per base
    }

    report = {
        "seed": args.seed,
        "n_per_cell": args.n,
        "width": WIDTH,
        "answer_width": ANSWER_WIDTH,
        "n_known_triples_checked": len(known),
        "cells": cells_report,
        "overlap": overlap,
        "max_prompt_len": max_prompt,
        "n_unique_query_triples": len(used),
        "n_rows_total": sum(len(r) for r in sets.values()),
        "checks": checks,
        "PASS": all(v is True for k, v in checks.items()
                    if k != "unique_queries_across_battery"
                    and k != "query_carries_exact"),
    }

    for name, rows in sets.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "test.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    (out / "meta.json").write_text(json.dumps(
        {"purpose": "P0.6 retention battery rows (eval only)",
         "test_bases": "cell-specific", "width": WIDTH,
         "answer_width": ANSWER_WIDTH, "n_per_cell": args.n,
         "seed": args.seed, "audit": report}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not (report["PASS"] and checks["unique_queries_across_battery"]
            and checks["query_carries_exact"]):
        raise SystemExit("AUDIT FAILED - do not score models on this set")


if __name__ == "__main__":
    main()
