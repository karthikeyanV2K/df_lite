"""
Subtraction data: x-y-z in base B (B in 3..16), with a held-out borrow composition.

Fork of `data/gen_h4.py` (3-operand addition) with subtraction semantics. The
mirrored quantities:

    addition                 subtraction
    carry out of column i     borrow out of column i   (0, 1 or 2)
    n_carries = count         n_borrows = count
    all 3 columns carry       all 3 columns borrow

Two subtrahends are required so the borrow out of a column can be 2, exactly
mirroring the carry-2 discovery of P0.3.

Answer format (5 characters, fixed width):

    [sign][d3][d2][d1][d0]

`sign` is '0' for a non-negative result and '-' for a negative one; the four
digits are the true magnitude |x-y-z|, zero padded. The field is 5 wide because
|x-y-z| can reach 2*B^3-2, which needs four base-B digits (2*B^3-2 < B^4 for
B >= 3). A 4-wide field would force |r| < B^3 and delete the ~16.7% of rows
whose final borrow is 2.

The curriculum cap counts the NUMBER of columns that borrow (not the contiguity
of the chain), matching gen_h4.py's `n_carries`. The held-out composition is
"all 3 columns borrow".

Outputs:
  train.jsonl, val.jsonl
  test_k<K>/test.jsonl      for every K in --ks_test (held-out composition)
  test_indist/test.jsonl    <=1-borrow queries, for the learned-task check
  meta.json                 stats + audit results

Usage:
  python data/gen_sub.py --out_dir data/sub1_xfer --max_borrow_cols_train 1 --seed 20261124
  python data/gen_sub.py --out_dir data/sub_common --test_all_borrow --n_test 2000 --seed 20261123
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DIGITS = "0123456789ABCDEF"
SIGN = "-"


def fmt(n: int, base: int, width: int) -> str:
    """Fixed-width base-B representation. Raises if the value does not fit."""
    s = ""
    for _ in range(width):
        s = DIGITS[n % base] + s
        n //= base
    if n:
        raise ValueError(f"{n} does not fit in {width} base-{base} digits")
    return s


def fmt_answer(r: int, base: int, width: int = 4) -> str:
    """Signed, fixed-width answer: [sign][magnitude in `width` digits]."""
    if r < 0:
        return SIGN + fmt(-r, base, width)
    return "0" + fmt(r, base, width)


def borrow_profile(x: int, y: int, z: int, base: int, width: int) -> list[int]:
    """Borrow OUT of each column, least significant first. Values are 0, 1 or 2.

    The borrow out of column i is ceil(-t_i / base) where
    t_i = x_i - y_i - z_i - borrow_in.  The borrow value is at most 2 because
    the largest possible deficit is 2*(base-1) + 2 = 2*base.
    """
    m = 0
    prof: list[int] = []
    for i in range(width):
        xi = (x // (base**i)) % base
        yi = (y // (base**i)) % base
        zi = (z // (base**i)) % base
        t = xi - yi - zi - m
        m = -(t // base) if t < 0 else 0
        prof.append(m)
    return prof


def n_borrows(prof: list[int]) -> int:
    """Number of columns that borrow. The mirror of gen_h4.n_carries."""
    return sum(1 for v in prof if v > 0)


def make_row(x: int, y: int, z: int, base: int, width: int,
             demos: list[tuple[int, int, int]]) -> dict:
    prompt = ""
    for a, b, c in demos:
        prompt += (
            f"{fmt(a, base, width)}{SIGN}{fmt(b, base, width)}{SIGN}{fmt(c, base, width)}"
            f"={fmt_answer(a - b - c, base, width + 1)}\n"
        )
    prompt += f"{fmt(x, base, width)}{SIGN}{fmt(y, base, width)}{SIGN}{fmt(z, base, width)}="
    answer = fmt_answer(x - y - z, base, width + 1)
    prof = borrow_profile(x, y, z, base, width)
    return {
        "prompt": prompt,
        "answer": answer,
        "text": prompt + answer,
        "meta": {
            "base": base,
            "n_demos": len(demos),
            "a": x,
            "b": y,
            "c": z,
            "width": width,
            "borrows": n_borrows(prof),
            "borrow_profile": prof,
            "demo_borrows": [n_borrows(borrow_profile(a, b, c, base, width))
                             for a, b, c in demos],
            "demo_borrow_profiles": [borrow_profile(a, b, c, base, width)
                                     for a, b, c in demos],
            "result": x - y - z,
        },
    }


def rand_triple(base: int, width: int, rng: random.Random) -> tuple[int, int, int]:
    hi = base**width
    return rng.randrange(hi), rng.randrange(hi), rng.randrange(hi)


def triple_with_borrows(base: int, width: int, rng: random.Random,
                        max_cols: int = 99,
                        max_value: int = 99,
                        all_borrow: bool = False,
                        exact_value: int | None = None) -> tuple[int, int, int]:
    """Draw a triple matching the requested borrow profile.

    max_cols    - the number of columns that borrow must be <= max_cols
    max_value   - every individual borrow value must be <= max_value
    all_borrow  - the number of columns that borrow must equal `width`
    exact_value - if not None, EVERY individual borrow value must equal it
    """
    for _ in range(400_000):
        x, y, z = rand_triple(base, width, rng)
        prof = borrow_profile(x, y, z, base, width)
        if exact_value is not None:
            if all(v > 0 for v in prof) and all(v == exact_value for v in prof):
                return x, y, z
        elif all_borrow:
            if all(v > 0 for v in prof):
                return x, y, z
        elif max_cols >= n_borrows(prof) and all(v <= max_value for v in prof):
            return x, y, z
    raise RuntimeError(
        f"no triple in base {base} width {width} with "
        f"{'all columns borrowing, every borrow value exactly ' + str(exact_value) if exact_value is not None else ('all columns borrowing' if all_borrow else f'<= {max_cols} borrowing columns, borrow value <= {max_value}')}"
    )


def load_forbidden(dirs: list[Path], own_rows: list[dict]) -> set:
    """The query triples that the generated test rows must not reproduce.

    `own_rows` is the train+val split of this run; `dirs` are other data dirs
    whose train+val AND test query triples must also be avoided (used to keep
    the one-shot common row sets disjoint from every curriculum and from each
    other).
    """
    forb: set[tuple[int, int, int, int]] = set()
    for r in own_rows:
        m = r["meta"]
        forb.add((m["a"], m["b"], m["c"], m["base"]))
    for d in dirs:
        files = [d / "train.jsonl", d / "val.jsonl"]
        files += sorted(d.glob("test_k*/test.jsonl"))
        files += sorted(d.glob("test_indist*/test.jsonl"))
        for f in files:
            if not f.exists():
                continue
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                m = json.loads(line)["meta"]
                forb.add((m["a"], m["b"], m["c"], m["base"]))
    return forb


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_line(line: str, base: int) -> tuple[int, int, int, int]:
    """Parse '<x>-<y>-<z>=<answer>' into (x, y, z, answer)."""
    lhs, rhs = line.split("=", 1)
    xs = lhs.split(SIGN)
    if len(xs) != 3:
        raise ValueError(f"not a 3-operand line: {line!r}")
    ans = int(rhs, base) if rhs[0] != SIGN else -int(rhs[1:], base)
    return int(xs[0], base), int(xs[1], base), int(xs[2], base), ans


def audit(train: list[dict], val: list[dict], tests: dict[int, list[dict]],
          indist: list[dict], max_cols_train: int, max_value_train: int,
          all_borrow_test: bool, width: int, block_size: int,
          external_forbidden: set | None = None,
          extra_rows: list[dict] | None = None) -> dict:
    """Independent checks on the files that were actually written."""
    out: dict = {}
    if external_forbidden is None:
        external_forbidden = set()
    if extra_rows is None:
        extra_rows = []

    def rows_check(rows: list[dict], name: str) -> None:
        if not rows:
            out[name] = {"n": 0}
            return
        out[name] = {
            "n": len(rows),
            "max_query_borrows": max(r["meta"]["borrows"] for r in rows),
            "max_demo_borrows": max((max(r["meta"]["demo_borrows"], default=0) for r in rows), default=0),
            "max_borrow_value": max((max(r["meta"]["borrow_profile"]) for r in rows), default=0),
            "max_prompt_len": max(len(r["prompt"]) for r in rows),
            "max_text_len": max(len(r["text"]) for r in rows),
            "n_negative_results": sum(1 for r in rows if r["meta"]["result"] < 0),
        }

    rows_check(train, "train")
    rows_check(val, "val")
    rows_check(indist, "test_indist")
    for k, rows in tests.items():
        rows_check(rows, f"test_k{k}")
        out[f"test_k{k}"]["min_query_borrows"] = min(r["meta"]["borrows"] for r in rows)

    # Answer round-trip on every split, parsed back from the rendered text.
    bad = 0
    for rows in [train, val, indist, *tests.values()]:
        for r in rows:
            x, y, z, ans = parse_line(r["prompt"].splitlines()[-1] + r["answer"], r["meta"]["base"])
            if x - y - z != ans:
                bad += 1
    out["answer_roundtrip_failures"] = bad

    # The borrow profile must agree with the arithmetic.
    bad_profile = 0
    for rows in [train, val, indist, *tests.values()]:
        for r in rows:
            m = r["meta"]
            if borrow_profile(m["a"], m["b"], m["c"], m["base"], m["width"]) != m["borrow_profile"]:
                bad_profile += 1
            if m["result"] != m["a"] - m["b"] - m["c"]:
                bad_profile += 1
    out["borrow_profile_failures"] = bad_profile

    # No exact query-triple overlap between the training split and any test set.
    train_triples = {(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"], r["meta"]["base"])
                     for r in train}
    overlap = {}
    for k, rows in tests.items():
        overlap[f"test_k{k}"] = sum(
            1 for r in rows
            if (r["meta"]["a"], r["meta"]["b"], r["meta"]["c"], r["meta"]["base"]) in train_triples
        )
    out["test_query_overlap"] = overlap

    # The external forbidden set (other data dirs) must also be respected.
    ext_overlap = 0
    for rows in [train, val, indist, *tests.values(), extra_rows]:
        for r in rows:
            m = r["meta"]
            if (m["a"], m["b"], m["c"], m["base"]) in external_forbidden:
                ext_overlap += 1
    out["external_forbidden_overlap"] = ext_overlap
    out["n_external_forbidden"] = len(external_forbidden)

    out["checks"] = {
        "train_cap": (not train) or (out["train"]["max_query_borrows"] <= max_cols_train
                                     and out["train"]["max_demo_borrows"] <= max_cols_train),
        "train_borrow_value_cap": (not train) or (out["train"]["max_borrow_value"] <= max_value_train),
        "indist_cap": out["test_indist"]["max_query_borrows"] <= 1
        and out["test_indist"]["max_demo_borrows"] <= 1,
        "test_all_borrow": (not all_borrow_test) or all(
            out[f"test_k{k}"]["min_query_borrows"] == width for k in tests
        ),
        "context_fits": all(v["max_text_len"] <= block_size for v in out.values()
                            if isinstance(v, dict) and "max_text_len" in v),
        "answer_roundtrip": bad == 0,
        "borrow_profile": bad_profile == 0,
        "no_test_overlap": all(v == 0 for v in overlap.values()),
        "no_external_overlap": ext_overlap == 0,
        "answer_width_fixed": all(len(r["answer"]) == width + 2 for rows in
                                  [train, val, indist, *tests.values()] for r in rows),
    }
    out["PASS"] = all(out["checks"].values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--train_bases", type=str, default="3,4,5,6,7,8,9,10,11,12,13,14,15,16")
    ap.add_argument("--test_base", type=int, default=10)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--ks_train", type=str, default="1,2,3,4,5,6")
    ap.add_argument("--ks_test", type=str, default="0,1,2,3,4,5,6")
    ap.add_argument("--n_train", type=int, default=100_000)
    ap.add_argument("--n_val", type=int, default=5_000)
    ap.add_argument("--n_test", type=int, default=2_000)
    ap.add_argument("--max_borrow_cols_train", type=int, default=1,
                    help="the number of columns that borrow is at most this in train/val")
    ap.add_argument("--max_borrow_value_train", type=int, default=2,
                    help="every individual borrow value is at most this in train/val")
    ap.add_argument("--test_all_borrow", action="store_true",
                    help="test/indist queries have every column borrowing (the held-out composition)")
    ap.add_argument("--indist_natural", action="store_true",
                    help="also write test_indist_nat/test.jsonl: the natural borrow mix "
                         "(no cap), which is in-distribution for the sub3 curriculum")
    ap.add_argument("--demo_borrow_value", type=int, default=0,
                    help="0 = natural (default); 1 or 2 = every DEMO borrow value is exactly "
                         "this, while the query's borrow values stay free. Used to build a "
                         "demo-controlled row set for the joint-coverage stratification.")
    ap.add_argument("--forbid_from", nargs="*", default=[],
                    help="other data dirs whose train+val query triples must not appear "
                         "in this run's test rows. The run's own train+val split is "
                         "always forbidden.")
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--test_seed", type=int, default=None,
                    help="independent RNG for the test rows; default reuses the --seed stream")
    args = ap.parse_args()

    if args.max_borrow_value_train < 1:
        raise SystemExit("max_borrow_value_train must be >= 1")
    if args.max_borrow_value_train > 2:
        raise SystemExit("the borrow value cannot exceed 2")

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
        raise SystemExit("base 2 excluded: keep the family identical to the addition curricula")

    def sample_train(n: int) -> list[dict]:
        rows = []
        for _ in range(n):
            base = rng.choice(bases)
            k = rng.choice(ks_train)
            demos = [triple_with_borrows(base, args.width, rng,
                                         max_cols=args.max_borrow_cols_train,
                                         max_value=args.max_borrow_value_train)
                     for _ in range(k)]
            x, y, z = triple_with_borrows(base, args.width, rng,
                                          max_cols=args.max_borrow_cols_train,
                                          max_value=args.max_borrow_value_train)
            rows.append(make_row(x, y, z, base, args.width, demos))
        return rows

    def sample_test(n: int, k: int, indist: bool = False,
                    natural: bool = False,
                    demo_exact_value: int | None = None,
                    query_exact_value: int | None = None) -> list[dict]:
        rows = []
        attempts = 0

        def draw(fn) -> tuple[int, int, int]:
            """Draw a triple, rejecting any that is in the forbidden set."""
            nonlocal attempts
            while True:
                attempts += 1
                if attempts > 50_000_000:
                    raise RuntimeError("too many rejection attempts: the forbidden "
                                       "set has exhausted the allowed triple space")
                t = fn()
                if (t[0], t[1], t[2], args.test_base) not in forbidden:
                    return t

        for _ in range(n):
            if indist:
                demos = [draw(lambda: triple_with_borrows(args.test_base, args.width,
                                                           test_rng, max_cols=1))
                         for _ in range(k)]
                x, y, z = draw(lambda: triple_with_borrows(args.test_base, args.width,
                                                           test_rng, max_cols=1))
            elif natural:
                # the natural borrow mix: no cap at all (every borrow value is <= 2 anyway)
                demos = [draw(lambda: triple_with_borrows(args.test_base, args.width,
                                                           test_rng, max_cols=args.width,
                                                           max_value=2))
                         for _ in range(k)]
                x, y, z = draw(lambda: triple_with_borrows(args.test_base, args.width,
                                                           test_rng, max_cols=args.width,
                                                           max_value=2))
            elif args.test_all_borrow:
                demos = [draw(lambda: triple_with_borrows(args.test_base, args.width,
                                                           test_rng, all_borrow=True,
                                                           exact_value=demo_exact_value))
                         for _ in range(k)]
                x, y, z = draw(lambda: triple_with_borrows(args.test_base, args.width,
                                                           test_rng, all_borrow=True,
                                                           exact_value=query_exact_value))
            else:
                demos = [draw(lambda: triple_with_borrows(args.test_base, args.width,
                                                           test_rng,
                                                           max_cols=args.max_borrow_cols_train,
                                                           max_value=args.max_borrow_value_train))
                         for _ in range(k)]
                x, y, z = draw(lambda: triple_with_borrows(args.test_base, args.width,
                                                           test_rng,
                                                           max_cols=args.max_borrow_cols_train,
                                                           max_value=args.max_borrow_value_train))
            rows.append(make_row(x, y, z, args.test_base, args.width, demos))
        return rows

    print(f"bases {bases[0]}-{bases[-1]}  test base {args.test_base}  width {args.width}")
    print(f"train cap: <= {args.max_borrow_cols_train} borrowing columns, "
          f"borrow value <= {args.max_borrow_value_train}")
    print(f"test: {'all columns borrow' if args.test_all_borrow else 'capped'}")

    demo_ev = None if args.demo_borrow_value == 0 else args.demo_borrow_value
    train = sample_train(args.n_train)
    val = sample_train(args.n_val)
    forbidden = load_forbidden([Path(d) for d in args.forbid_from], train + val)
    external_forbidden = set(forbidden)
    for r in train + val:
        m = r["meta"]
        external_forbidden.discard((m["a"], m["b"], m["c"], m["base"]))
    print(f"forbidden query triples: {len(forbidden):,} "
          f"(external: {len(external_forbidden):,})")
    tests = {k: sample_test(args.n_test, k, demo_exact_value=demo_ev) for k in ks_test}
    indist = sample_test(args.n_test, 6, indist=True)
    indist_nat = sample_test(args.n_test, 6, natural=True) if args.indist_natural else []

    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    for k, rows in tests.items():
        write_jsonl(out / f"test_k{k}" / "test.jsonl", rows)
    write_jsonl(out / "test_indist" / "test.jsonl", indist)
    if args.indist_natural:
        write_jsonl(out / "test_indist_nat" / "test.jsonl", indist_nat)

    report = audit(train, val, tests, indist, args.max_borrow_cols_train,
                   args.max_borrow_value_train, args.test_all_borrow, args.width,
                   args.block_size, external_forbidden=external_forbidden,
                   extra_rows=indist_nat)
    if indist_nat:
        nat = audit(train, val, {}, indist_nat, args.width, 2, False, args.width,
                    args.block_size)
        report["indist_nat"] = {
            "n": len(indist_nat),
            "max_query_borrows": max(r["meta"]["borrows"] for r in indist_nat),
            "max_demo_borrows": max((max(r["meta"]["demo_borrows"], default=0)
                                     for r in indist_nat), default=0),
            "max_borrow_value": max(max(r["meta"]["borrow_profile"]) for r in indist_nat),
            "answer_roundtrip_failures": nat["answer_roundtrip_failures"],
            "borrow_profile_failures": nat["borrow_profile_failures"],
            "max_text_len": max(len(r["text"]) for r in indist_nat),
        }
        report["checks"]["indist_nat_roundtrip"] = nat["answer_roundtrip_failures"] == 0
        report["checks"]["indist_nat_profile"] = nat["borrow_profile_failures"] == 0
        report["PASS"] = all(report["checks"].values())
    meta = {
        "task": "x-y-z",
        "train_bases": bases,
        "test_base": args.test_base,
        "width": args.width,
        "answer_width": args.width + 2,
        "answer_format": "[sign][d3][d2][d1][d0], sign in {'0','-'}",
        "ks_train": ks_train,
        "ks_test": ks_test,
        "max_borrow_cols_train": args.max_borrow_cols_train,
        "max_borrow_value_train": args.max_borrow_value_train,
        "test_all_borrow": args.test_all_borrow,
        "demo_borrow_value": args.demo_borrow_value,
        "forbid_from": list(args.forbid_from),
        "n_forbidden": len(forbidden),
        "n_train": args.n_train,
        "n_val": args.n_val,
        "n_test": args.n_test,
        "seed": args.seed,
        "test_seed": args.test_seed if args.test_seed is not None else args.seed,
        "audit": report,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["PASS"]:
        raise SystemExit("AUDIT FAILED - do not train on this data")


if __name__ == "__main__":
    main()
