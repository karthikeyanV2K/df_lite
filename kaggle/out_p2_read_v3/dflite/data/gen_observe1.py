"""
OBSERVE-1 Arm C: meta-training data for in-context rule inference.

Task family: addition in base B, for B in a set of training bases. The test base
is HELD OUT — the model never sees it during training, so it cannot memorize
base-10 addition. It must infer the base from k demonstrations and apply it,
including carry chaining.

Format (k=2, base 5, width 3):
    012+034=101       <- demo
    244+301=1100      <- demo
    277+937=          <- query (model completes the sum)

Why this is a fair test of "observation rather than repetition":
  - Arm A showed repetition needs ~1000 observations of a composition it was
    never shown. Here the model is never shown base 10 AT ALL, at any k.
  - If in-context observation beats repetition's 1000, the mechanism is real.
  - The control is the same model with k=0: without observations it must guess
    the base, so accuracy should sit near chance.

Each row's prompt contains the demos, so the loss (masked to the answer) trains
the model to USE the demos, never to reproduce them.

Outputs:
  train.jsonl, val.jsonl          mixed bases, mixed k
  test.jsonl                      held-out base, fixed k (for train.py)
  test_k<K>/test.jsonl            held-out base at each k, for the k sweep
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DIGITS = "0123456789ABCDEF"


def fmt(n: int, base: int, width: int) -> str:
    """Fixed-width base-B representation, zero padded on the left."""
    s = ""
    for _ in range(width):
        s = DIGITS[n % base] + s
        n //= base
    return s


def count_carries_base(a: int, b: int, base: int, width: int) -> int:
    carry, n = 0, 0
    for i in range(width):
        s = (a // (base**i)) % base + (b // (base**i)) % base + carry
        carry = 1 if s >= base else 0
        n += carry
    return n


def make_row(
    a: int,
    b: int,
    base: int,
    width: int,
    demos: list[tuple[int, int]],
) -> dict:
    prompt = ""
    for x, y in demos:
        prompt += f"{fmt(x, base, width)}+{fmt(y, base, width)}={fmt(x + y, base, width + 1)}\n"
    prompt += f"{fmt(a, base, width)}+{fmt(b, base, width)}="
    answer = fmt(a + b, base, width + 1)
    return {
        "prompt": prompt,
        "answer": answer,
        "text": prompt + answer,
        "meta": {
            "base": base,
            "n_demos": len(demos),
            "a": a,
            "b": b,
            "width": width,
            "carries": count_carries_base(a, b, base, width),
        },
    }


def rand_pair(base: int, width: int, rng: random.Random) -> tuple[int, int]:
    hi = base**width
    return rng.randrange(hi), rng.randrange(hi)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    bases = sorted({r["meta"]["base"] for r in rows})
    ks = sorted({r["meta"]["n_demos"] for r in rows})
    return {
        "n": len(rows),
        "bases": bases,
        "n_demos": ks,
        "carry_mean": round(sum(r["meta"]["carries"] for r in rows) / len(rows), 3),
        "max_prompt_len": max(len(r["prompt"]) for r in rows),
        "max_text_len": max(len(r["text"]) for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--train_bases", type=str, default="2,3,4,5,6,7,8,9,11,12,13,14,15,16")
    ap.add_argument("--test_base", type=int, default=10)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--ks_train", type=str, default="1,2,3,4,5,6,7,8")
    ap.add_argument("--ks_test", type=str, default="0,1,2,3,5,8")
    ap.add_argument("--n_train", type=int, default=200_000)
    ap.add_argument("--n_val", type=int, default=5_000)
    ap.add_argument("--n_test", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--cap_base", type=int, default=-1,
                    help="restrict this training base to at most --cap_max_carries carries")
    ap.add_argument("--cap_max_carries", type=int, default=-1)
    ap.add_argument("--test_min_carries", type=int, default=-1,
                    help="test queries must chain at least this many carries")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_bases = [int(x) for x in args.train_bases.split(",") if x.strip()]
    ks_train = [int(x) for x in args.ks_train.split(",") if x.strip()]
    ks_test = [int(x) for x in args.ks_test.split(",") if x.strip()]

    if args.test_base in train_bases:
        capped = args.test_base == args.cap_base and args.cap_max_carries >= 0
        if not capped:
            raise SystemExit(
                f"test base {args.test_base} is in train_bases without a carry cap; "
                "the model could memorize it and the test is meaningless. "
                "Either drop it from train_bases or set --cap_base/--cap_max_carries."
            )
        print(
            f"NOTE: test base {args.test_base} is in training but CAPPED at "
            f"{args.cap_max_carries} carries — the held-out region is compositions, not the base."
        )
    hi = args.test_base ** args.width

    def sample_rows(n: int, bases: list[int], ks: list[int], test_base: int | None) -> list[dict]:
        rows: list[dict] = []
        for _ in range(n):
            base = rng.choice(bases) if test_base is None else test_base
            k = rng.choice(ks)
            # Demo pairs come from the SAME base as the query: they define the rule.
            # The carry cap applies to demos too, so the capped base never shows
            # the held-out composition anywhere in training.
            demos = []
            for _ in range(k):
                guard = 0
                while True:
                    guard += 1
                    if guard > 4000:
                        break
                    x, y = rand_pair(base, args.width, rng)
                    if base == args.cap_base and args.cap_max_carries >= 0:
                        if count_carries_base(x, y, base, args.width) > args.cap_max_carries:
                            continue
                    break
                demos.append((x, y))
            guard = 0
            while True:
                guard += 1
                if guard > 4000:
                    break
                a, b = rand_pair(base, args.width, rng)
                c = count_carries_base(a, b, base, args.width)
                if base == args.cap_base and args.cap_max_carries >= 0 and c > args.cap_max_carries:
                    continue
                if test_base is not None and args.test_min_carries >= 0 and c < args.test_min_carries:
                    continue
                break
            rows.append(make_row(a, b, base, args.width, demos))
        return rows

    print(f"training bases (base {args.test_base} EXCLUDED): {train_bases}")
    print(f"test base: {args.test_base}, widths: operand={args.width} answer={args.width + 1}")

    train_rows = sample_rows(args.n_train, train_bases, ks_train, None)
    val_rows = sample_rows(args.n_val, train_bases, ks_train, None)

    # Held-out base test sets, one per k. Queries span the full carry range so the
    # sweep shows whether chaining transfers with the base.
    for k in ks_test:
        rows = []
        guard = 0
        while len(rows) < args.n_test:
            guard += 1
            if guard > args.n_test * 5000:
                break
            demos = [rand_pair(args.test_base, args.width, rng) for _ in range(k)]
            a, b = rand_pair(args.test_base, args.width, rng)
            if args.test_min_carries >= 0 and count_carries_base(a, b, args.test_base, args.width) < args.test_min_carries:
                continue
            rows.append(make_row(a, b, args.test_base, args.width, demos))
        if k == 3:
            write_jsonl(out / "test.jsonl", rows)
        write_jsonl(out / f"test_k{k}" / "test.jsonl", rows)

    write_jsonl(out / "train.jsonl", train_rows)
    write_jsonl(out / "val.jsonl", val_rows)

    # A pure base-10 control trained by standard repetition, for reference.
    rep = Path(str(out) + "_repeat")
    rep.mkdir(parents=True, exist_ok=True)
    rep_rows = []
    for _ in range(args.n_train):
        a, b = rand_pair(args.test_base, args.width, rng)
        rep_rows.append(make_row(a, b, args.test_base, args.width, []))
    write_jsonl(rep / "train.jsonl", rep_rows)
    write_jsonl(rep / "val.jsonl", rep_rows[: args.n_val])
    write_jsonl(rep / "test.jsonl", rep_rows[: args.n_test])

    meta = {
        "train_bases": train_bases,
        "test_base": args.test_base,
        "width": args.width,
        "answer_width": args.width + 1,
        "ks_train": ks_train,
        "ks_test": ks_test,
        "train": stats(train_rows),
        "val": stats(val_rows),
        "test_k3": stats([json.loads(l) for l in (out / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
        "repeat_control": stats(rep_rows),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
