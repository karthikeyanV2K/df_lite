"""
P0.3 data: carry-state factorial.

Two arms, same task family as H4/H5/H6 (`AAA+BBB+CCC=DDDD`, width 3, bases 3-16):

  A_depth3_no_c2   query and demos have carry_profile EXACTLY (1,1,1):
                   three carried columns, every carry-out is 1, no carry-2.
  B_depth2_c2_40   query and demos have <=2 carried columns; within a row with
                   c carried columns the number of carry-2 columns is
                   Binomial(c, 0.40), so 40% of carried columns are 2.
                   The carried-count marginal is the natural <=2 conditional.

Both arms share the same standard base-10 all-3-carry test rows (fresh seed),
so every A-vs-B-vs-H5-vs-H6 comparison is paired by row.

The original data/gen_h4.py is untouched (except an optional --test_seed).
This script only imports its primitives.

Usage:
  python data/gen_p03.py --arm A --out_dir data/p03_a_xfer --seed 20251115 --test_seed 31337
  python data/gen_p03.py --arm B --out_dir data/p03_b_xfer --seed 20251115 --test_seed 31337
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_h4 import (  # noqa: E402
    carry_profile,
    make_row,
    n_carries,
    parse_line,
    triple_with_carries,
    write_jsonl,
)

BASES = list(range(3, 17))
WIDTH = 3


def sample_a_triple(base: int, width: int, rng: random.Random) -> tuple[int, int, int]:
    """Uniform triple whose carry profile is exactly (1,1,1)."""
    hi = base ** width
    for _ in range(2_000_000):
        a, b, c = rng.randrange(hi), rng.randrange(hi), rng.randrange(hi)
        if carry_profile(a, b, c, base, width) == [1, 1, 1]:
            return a, b, c
    raise RuntimeError(f"no (1,1,1) triple in base {base}")


class BSampler:
    """<=2 carried columns, carry-2 at `rho` of carried columns.

    The carried-count marginal is held at the natural <=2 conditional
    distribution; within a row with c carried columns the number of 2s is
    Binomial(c, rho). Weighted rejection implements the reweighting exactly
    (up to the finite pool used to estimate the natural bucket masses).
    """

    def __init__(self, base: int, width: int, rho: float, pool_rng: random.Random,
                 pool_n: int = 200_000):
        self.base, self.width, self.rho, self.rng = base, width, rho, pool_rng
        hi = base ** width
        counts: Counter[tuple[int, int]] = Counter()
        for _ in range(pool_n):
            a, b, c = self.rng.randrange(hi), self.rng.randrange(hi), self.rng.randrange(hi)
            prof = carry_profile(a, b, c, base, width)
            cc = sum(1 for x in prof if x > 0)
            tt = sum(1 for x in prof if x == 2)
            if cc <= 2:
                counts[(cc, tt)] += 1
        total = sum(counts.values())
        if total == 0:
            raise RuntimeError(f"no <=2-carry triples in base {base}")
        p_nat = {k: v / total for k, v in counts.items()}
        q_c = {c: sum(v for (cc, _), v in p_nat.items() if cc == c) for c in (0, 1, 2)}
        q = {}
        for c in (0, 1, 2):
            for t in range(c + 1):
                q[(c, t)] = q_c[c] * math.comb(c, t) * rho ** t * (1 - rho) ** (c - t)
        missing = [k for k in q if q[k] > 1e-9 and k not in p_nat]
        if missing:
            raise RuntimeError(f"base {base}: target buckets absent from natural pool: {missing}")
        self.w = {k: q[k] / p_nat[k] for k in q if p_nat.get(k, 0.0) > 0.0}
        self.wmax = max(self.w.values())

    def sample(self) -> tuple[int, int, int]:
        hi = self.base ** self.width
        for _ in range(5_000_000):
            a = self.rng.randrange(hi)
            b = self.rng.randrange(hi)
            c = self.rng.randrange(hi)
            prof = carry_profile(a, b, c, self.base, self.width)
            cc = sum(1 for x in prof if x > 0)
            if cc > 2:
                continue
            tt = sum(1 for x in prof if x == 2)
            if self.rng.random() <= self.w[(cc, tt)] / self.wmax:
                return a, b, c
        raise RuntimeError(f"B sampler stuck in base {self.base}")


def build_samplers(arm: str, rho: float, bases: list[int], width: int,
                   rng: random.Random) -> dict[int, object]:
    if arm == "A":
        return {b: (lambda base=b: sample_a_triple(base, width, rng)) for b in bases}
    return {b: BSampler(b, width, rho, rng).sample for b in bases}


def sample_rows(arm: str, samplers: dict, n: int, ks: list[int], bases: list[int],
                width: int, rng: random.Random, fixed_base: int | None = None) -> list[dict]:
    rows = []
    for _ in range(n):
        base = fixed_base if fixed_base is not None else rng.choice(bases)
        k = rng.choice(ks)
        demos = [samplers[base]() for _ in range(k)]
        a, b, c = samplers[base]()
        rows.append(make_row(a, b, c, base, width, demos))
    return rows


def standard_test(n: int, k: int, width: int, rng: random.Random,
                  base: int = 10) -> list[dict]:
    rows = []
    for _ in range(n):
        demos = [triple_with_carries(base, width, rng, all_carry=True) for _ in range(k)]
        a, b, c = triple_with_carries(base, width, rng, all_carry=True)
        rows.append(make_row(a, b, c, base, width, demos))
    return rows


def c2_fraction(rows: list[dict]) -> float:
    carried = sum(1 for r in rows for x in r["meta"]["carry_profile"] if x > 0)
    twos = sum(1 for r in rows for x in r["meta"]["carry_profile"] if x == 2)
    return twos / carried if carried else 0.0


def audit(arm: str, train: list[dict], val: list[dict], indist: list[dict],
          tests: dict[int, list[dict]], width: int, block_size: int,
          rho: float) -> dict:
    out: dict = {"arm": arm}

    def policy_ok(r: dict) -> bool:
        prof = r["meta"]["carry_profile"]
        if arm == "A":
            return prof == [1, 1, 1]
        return sum(1 for x in prof if x > 0) <= 2

    out["policy_train"] = all(policy_ok(r) for r in train)
    out["policy_val"] = all(policy_ok(r) for r in val)
    out["policy_indist"] = all(policy_ok(r) for r in indist)
    out["c2_fraction_train"] = round(c2_fraction(train), 4)
    out["c2_fraction_val"] = round(c2_fraction(val), 4)
    out["c2_fraction_indist"] = round(c2_fraction(indist), 4)
    b10 = [r for r in train if r["meta"]["base"] == 10]
    out["c2_fraction_train_base10"] = round(c2_fraction(b10), 4) if b10 else None

    if arm == "A":
        out["dose_ok"] = out["c2_fraction_train"] == 0.0 and out["c2_fraction_indist"] == 0.0
    else:
        out["dose_ok"] = all(
            0.36 <= out[k] <= 0.44
            for k in ("c2_fraction_train", "c2_fraction_val", "c2_fraction_indist")
            if out[k] is not None
        )

    bad = 0
    for rows in [train, val, indist, *tests.values()]:
        for r in rows:
            a, b, c, ans = parse_line(r["prompt"].splitlines()[-1] + r["answer"], r["meta"]["base"])
            if a + b + c != ans:
                bad += 1
    out["answer_roundtrip_failures"] = bad

    out["test_all_carry"] = all(r["meta"]["carries"] == width for rows in tests.values() for r in rows)
    out["test_demos_all_carry"] = all(
        all(dc == width for dc in r["meta"]["demo_carries"])
        for k, rows in tests.items() if k > 0 for r in rows
    )
    out["test_base10"] = all(r["meta"]["base"] == 10 for rows in tests.values() for r in rows)
    out["max_prompt_len"] = max(len(r["prompt"]) for r in [*train, *val, *indist, *[x for rows in tests.values() for x in rows]])
    out["context_fits"] = out["max_prompt_len"] <= block_size

    train_triples = {(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"], r["meta"]["base"]) for r in train}
    out["test_query_overlap"] = {
        f"test_k{k}": sum(
            1 for r in rows
            if (r["meta"]["a"], r["meta"]["b"], r["meta"]["c"], r["meta"]["base"]) in train_triples
        )
        for k, rows in tests.items()
    }
    out["no_test_overlap"] = all(v == 0 for v in out["test_query_overlap"].values())

    out["checks"] = {
        "policy_train": out["policy_train"],
        "policy_val": out["policy_val"],
        "policy_indist": out["policy_indist"],
        "dose": out["dose_ok"],
        "answer_roundtrip": bad == 0,
        "test_all_carry": out["test_all_carry"],
        "test_demos_all_carry": out["test_demos_all_carry"],
        "test_base10": out["test_base10"],
        "context_fits": out["context_fits"],
        "no_test_overlap": out["no_test_overlap"],
    }
    out["PASS"] = all(out["checks"].values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=20251115)
    ap.add_argument("--test_seed", type=int, default=31337)
    ap.add_argument("--n_train", type=int, default=100_000)
    ap.add_argument("--n_val", type=int, default=5_000)
    ap.add_argument("--n_test", type=int, default=2_000)
    ap.add_argument("--ks_train", type=str, default="1,2,3,4,5,6")
    ap.add_argument("--ks_test", type=str, default="0,1,2,3,4,5,6")
    ap.add_argument("--rho", type=float, default=0.40, help="carry-2 fraction of carried columns (arm B)")
    ap.add_argument("--test_base", type=int, default=10)
    ap.add_argument("--width", type=int, default=WIDTH)
    ap.add_argument("--block_size", type=int, default=128)
    args = ap.parse_args()

    ks_train = [int(x) for x in args.ks_train.split(",") if x.strip()]
    ks_test = [int(x) for x in args.ks_test.split(",") if x.strip()]
    if 0 in ks_train:
        raise SystemExit("P0.3 trains with k>=1 demos; k=0 is P0.4's intervention")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_rng = random.Random(args.seed)
    test_rng = random.Random(args.test_seed)

    # Independent sampler pools per split so no RNG stream is shared.
    samplers = build_samplers(args.arm, args.rho, BASES, args.width, train_rng)
    train = sample_rows(args.arm, samplers, args.n_train, ks_train, BASES, args.width, train_rng)
    val = sample_rows(args.arm, samplers, args.n_val, ks_train, BASES, args.width, train_rng)

    indist_rng = random.Random(args.test_seed + 1)
    indist_samplers = build_samplers(args.arm, args.rho, [args.test_base], args.width, indist_rng)
    indist = sample_rows(args.arm, indist_samplers, args.n_test, [6], [args.test_base],
                         args.width, indist_rng, fixed_base=args.test_base)

    tests = {k: standard_test(args.n_test, k, args.width, test_rng, args.test_base) for k in ks_test}

    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    write_jsonl(out / "test_indist" / "test.jsonl", indist)
    for k, rows in tests.items():
        write_jsonl(out / f"test_k{k}" / "test.jsonl", rows)

    report = audit(args.arm, train, val, indist, tests, args.width, args.block_size, args.rho)
    meta = {
        "arm": args.arm,
        "train_bases": BASES,
        "test_base": args.test_base,
        "width": args.width,
        "answer_width": args.width + 1,
        "ks_train": ks_train,
        "ks_test": ks_test,
        "rho": args.rho if args.arm == "B" else 0.0,
        "train_seed": args.seed,
        "test_seed": args.test_seed,
        "n_train": args.n_train,
        "n_val": args.n_val,
        "n_test": args.n_test,
        "policy": (
            "carry_profile exactly (1,1,1) for query and demos"
            if args.arm == "A"
            else f"<=2 carried columns; carry-2 = Binomial(c, {args.rho}) within carried count c"
        ),
        "audit": report,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["PASS"]:
        raise SystemExit("AUDIT FAILED - do not train on this data")


if __name__ == "__main__":
    main()
