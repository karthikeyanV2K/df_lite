"""
H4 data: 3-operand addition with a held-out carry composition.

Task family: `AAA+BBB+CCC=DDDD` in base B, for B in 3..16.

Training contains at most ONE carry position per row (query and demos). The test
set is base 10 with ALL THREE columns carrying. So the 3-operand operation is
added by CPT, and the multi-carry composition is held out.

Three operands change the arithmetic: a column sum can reach 3*(base-1)+2, so the
carry out of a column can be 2, not just 0/1. The 2-operand prior never produced a
carry of 2. The generator propagates the full carry value and records the profile.

Base 2 is excluded: three 3-digit base-2 operands can sum to 21, which does not
fit a 4-digit base-2 answer.

Outputs:
  train.jsonl, val.jsonl
  test_k<K>/test.jsonl      for every K in --ks_test
  test_indist/test.jsonl    <=1-carry queries, for the learned-task check
  meta.json                 stats + audit results

Usage:
  python data/gen_h4.py --out_dir data/h4_xfer --n_train 100000
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DIGITS = "0123456789ABCDEF"


def fmt(n: int, base: int, width: int) -> str:
    """Fixed-width base-B representation. Raises if the value does not fit."""
    s = ""
    for _ in range(width):
        s = DIGITS[n % base] + s
        n //= base
    if n:
        raise ValueError(f"{n} does not fit in {width} base-{base} digits")
    return s


def carry_profile(a: int, b: int, c: int, base: int, width: int) -> list[int]:
    """Carry out of each column, least significant first. Values are 0, 1 or 2."""
    carry = 0
    prof = []
    for i in range(width):
        s = (a // (base**i)) % base + (b // (base**i)) % base + (c // (base**i)) % base + carry
        carry = s // base
        prof.append(carry)
    return prof


def n_carries(prof: list[int]) -> int:
    return sum(1 for x in prof if x > 0)


def make_row(a: int, b: int, c: int, base: int, width: int,
             demos: list[tuple[int, int, int]]) -> dict:
    prompt = ""
    for x, y, z in demos:
        prompt += (
            f"{fmt(x, base, width)}+{fmt(y, base, width)}+{fmt(z, base, width)}"
            f"={fmt(x + y + z, base, width + 1)}\n"
        )
    prompt += f"{fmt(a, base, width)}+{fmt(b, base, width)}+{fmt(c, base, width)}="
    answer = fmt(a + b + c, base, width + 1)
    prof = carry_profile(a, b, c, base, width)
    return {
        "prompt": prompt,
        "answer": answer,
        "text": prompt + answer,
        "meta": {
            "base": base,
            "n_demos": len(demos),
            "a": a,
            "b": b,
            "c": c,
            "width": width,
            "carries": n_carries(prof),
            "carry_profile": prof,
            "demo_carries": [n_carries(carry_profile(x, y, z, base, width)) for x, y, z in demos],
        },
    }


def rand_triple(base: int, width: int, rng: random.Random) -> tuple[int, int, int]:
    hi = base**width
    return rng.randrange(hi), rng.randrange(hi), rng.randrange(hi)


def triple_with_carries(base: int, width: int, rng: random.Random,
                        min_c: int = 0, max_c: int = 99,
                        all_carry: bool = False) -> tuple[int, int, int]:
    for _ in range(200_000):
        a, b, c = rand_triple(base, width, rng)
        prof = carry_profile(a, b, c, base, width)
        if all_carry:
            if all(x > 0 for x in prof):
                return a, b, c
        elif min_c <= n_carries(prof) <= max_c:
            return a, b, c
    raise RuntimeError(
        f"no triple in base {base} width {width} with "
        f"{'all columns carrying' if all_carry else f'{min_c}<=carries<={max_c}'}"
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_line(line: str, base: int) -> tuple[int, int, int, int]:
    lhs, rhs = line.split("=", 1)
    xs = lhs.split("+")
    if len(xs) != 3:
        raise ValueError(f"not a 3-operand line: {line!r}")
    return int(xs[0], base), int(xs[1], base), int(xs[2], base), int(rhs, base)


def audit(train: list[dict], tests: dict[int, list[dict]], indist: list[dict],
          max_carries_train: int, max_carries_indist: int, width: int,
          block_size: int) -> dict:
    """Independent checks on the files that were actually written."""
    out: dict = {}

    def rows_check(rows: list[dict], name: str) -> None:
        max_q = max(r["meta"]["carries"] for r in rows)
        max_d = max((max(r["meta"]["demo_carries"], default=0) for r in rows), default=0)
        max_prompt = max(len(r["prompt"]) for r in rows)
        out[name] = {
            "n": len(rows),
            "max_query_carries": max_q,
            "max_demo_carries": max_d,
            "max_prompt_len": max_prompt,
        }

    rows_check(train, "train")
    rows_check(indist, "test_indist")
    for k, rows in tests.items():
        rows_check(rows, f"test_k{k}")
        out[f"test_k{k}"]["min_query_carries"] = min(r["meta"]["carries"] for r in rows)
        out[f"test_k{k}"]["min_demo_carries"] = min(
            (min(r["meta"]["demo_carries"], default=0) for r in rows), default=0
        )

    # Answer round-trip on every split.
    bad = 0
    for rows in [train, indist, *tests.values()]:
        for r in rows:
            a, b, c, ans = parse_line(r["prompt"].splitlines()[-1] + r["answer"], r["meta"]["base"])
            if a + b + c != ans:
                bad += 1
    out["answer_roundtrip_failures"] = bad

    # No exact query-triple overlap between train and any test set.
    train_triples = {(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"], r["meta"]["base"]) for r in train}
    overlap = {}
    for k, rows in tests.items():
        overlap[f"test_k{k}"] = sum(
            1 for r in rows
            if (r["meta"]["a"], r["meta"]["b"], r["meta"]["c"], r["meta"]["base"]) in train_triples
        )
    out["test_query_overlap"] = overlap

    out["checks"] = {
        "train_cap": out["train"]["max_query_carries"] <= max_carries_train
        and out["train"]["max_demo_carries"] <= max_carries_train,
        "indist_cap": out["test_indist"]["max_query_carries"] <= max_carries_indist
        and out["test_indist"]["max_demo_carries"] <= max_carries_indist,
        "test_all_carry": all(
            out[f"test_k{k}"]["min_query_carries"] == width for k in tests
        ),
        "test_demos_all_carry": all(
            out[f"test_k{k}"]["min_demo_carries"] == width for k in tests if k > 0
        ),
        "context_fits": all(v["max_prompt_len"] <= block_size for v in out.values() if isinstance(v, dict) and "max_prompt_len" in v),
        "answer_roundtrip": bad == 0,
        "no_test_overlap": all(v == 0 for v in overlap.values()),
    }
    out["PASS"] = all(out["checks"].values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="data/h4_xfer")
    ap.add_argument("--train_bases", type=str, default="3,4,5,6,7,8,9,10,11,12,13,14,15,16")
    ap.add_argument("--test_base", type=int, default=10)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--ks_train", type=str, default="1,2,3,4,5,6")
    ap.add_argument("--ks_test", type=str, default="0,1,2,3,4,5,6")
    ap.add_argument("--n_train", type=int, default=100_000)
    ap.add_argument("--n_val", type=int, default=5_000)
    ap.add_argument("--n_test", type=int, default=2_000)
    ap.add_argument("--max_carries_train", type=int, default=1)
    ap.add_argument("--max_carries_indist", type=int, default=1)
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--test_seed", type=int, default=None,
                    help="independent RNG for test/indist rows; default reuses --seed stream (prior behavior)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    test_rng = rng if args.test_seed is None else random.Random(args.test_seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    bases = [int(x) for x in args.train_bases.split(",") if x.strip()]
    ks_train = [int(x) for x in args.ks_train.split(",") if x.strip()]
    ks_test = [int(x) for x in args.ks_test.split(",") if x.strip()]
    if args.test_base not in bases:
        raise SystemExit("test_base must be in train_bases: the base is known, the composition is held out")
    if 2 in bases:
        raise SystemExit("base 2 excluded: three 3-digit operands overflow a 4-digit answer")

    def sample_train(n: int) -> list[dict]:
        rows = []
        for _ in range(n):
            base = rng.choice(bases)
            k = rng.choice(ks_train)
            demos = [triple_with_carries(base, args.width, rng, max_c=args.max_carries_train)
                     for _ in range(k)]
            a, b, c = triple_with_carries(base, args.width, rng, max_c=args.max_carries_train)
            rows.append(make_row(a, b, c, base, args.width, demos))
        return rows

    def sample_test(n: int, k: int, indist: bool = False) -> list[dict]:
        rows = []
        for _ in range(n):
            if indist:
                demos = [triple_with_carries(args.test_base, args.width, test_rng,
                                             max_c=args.max_carries_indist)
                         for _ in range(k)]
                a, b, c = triple_with_carries(args.test_base, args.width, test_rng,
                                              max_c=args.max_carries_indist)
            else:
                demos = [triple_with_carries(args.test_base, args.width, test_rng, all_carry=True)
                         for _ in range(k)]
                a, b, c = triple_with_carries(args.test_base, args.width, test_rng, all_carry=True)
            rows.append(make_row(a, b, c, args.test_base, args.width, demos))
        return rows

    print(f"bases {bases[0]}-{bases[-1]}  test base {args.test_base}  width {args.width}")
    print(f"train cap {args.max_carries_train} carry  test all {args.width} columns carry")
    train = sample_train(args.n_train)
    val = sample_train(args.n_val)
    tests = {k: sample_test(args.n_test, k) for k in ks_test}
    indist = sample_test(args.n_test, 6, indist=True)

    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    for k, rows in tests.items():
        write_jsonl(out / f"test_k{k}" / "test.jsonl", rows)
    write_jsonl(out / "test_indist" / "test.jsonl", indist)

    report = audit(train, tests, indist, args.max_carries_train,
                   args.max_carries_indist, args.width, args.block_size)
    meta = {
        "train_bases": bases,
        "test_base": args.test_base,
        "width": args.width,
        "answer_width": args.width + 1,
        "ks_train": ks_train,
        "ks_test": ks_test,
        "max_carries_train": args.max_carries_train,
        "max_carries_indist": args.max_carries_indist,
        "n_train": args.n_train,
        "n_val": args.n_val,
        "n_test": args.n_test,
        "audit": report,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["PASS"]:
        raise SystemExit("AUDIT FAILED — do not train on this data")


if __name__ == "__main__":
    main()
