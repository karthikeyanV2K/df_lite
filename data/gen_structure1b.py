"""
STRUCTURE-1B: the fair version of the length test.

STRUCTURE-1 failed the 4-digit split, but the failure was confounded: the
answer was zero-padded to width+1, so the model learned "answer is exactly 4
characters". A 4-digit input got a 4-character answer by construction. That
measures format recall, not arithmetic.

Two fixes:

  1. FIXED ANSWER WIDTH. Every answer is padded to the same width (default 6),
     so output length carries no information. 3+4 -> "000007", 4000+5000 ->
     "009000".

  2. VARIABLE INPUT WIDTH IN TRAINING. Train on widths 1..3 (mixed), so the
     "=" marker sits at a different absolute position every time. The model
     cannot use absolute position as a signal for "start computing". Test on
     width 4 and 5, which never appear in training.

Splits:
  iid          train/test same width range
  length       train widths 1..3, test widths 4..5
  digit        no digit 5 anywhere in the ones place during training
  carry        at most 1 carry during training, exactly 3 at test
  carry_wide   4-digit operands, <=1 carry train, >=3 carries test

Format: 012+034=000046   (out_width=6)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def count_carries(a: int, b: int, width: int) -> int:
    carry = 0
    count = 0
    for i in range(width):
        da = (a // (10**i)) % 10
        db = (b // (10**i)) % 10
        s = da + db + carry
        carry = 1 if s >= 10 else 0
        count += carry
    return count


def make_example(a: int, b: int, width: int, out_width: int) -> dict:
    prompt = f"{a:0{width}d}+{b:0{width}d}="
    answer = f"{a + b:0{out_width}d}"
    return {
        "prompt": prompt,
        "answer": answer,
        "text": prompt + answer,
        "meta": {
            "a": a,
            "b": b,
            "width": width,
            "out_width": out_width,
            "carries": count_carries(a, b, width),
            "ones_a": a % 10,
            "ones_b": b % 10,
        },
    }


def sample(
    n: int,
    width_lo: int,
    width_hi: int,
    out_width: int,
    rng: random.Random,
    max_carries: int | None = None,
    min_carries: int | None = None,
    exclude_ones_5: bool = False,
) -> list[dict]:
    out: list[dict] = []
    guard = 0
    limit = n * 4000
    while len(out) < n:
        guard += 1
        if guard > limit:
            raise RuntimeError(
                f"could not sample {n} examples with width {width_lo}..{width_hi}, "
                f"max_carries={max_carries}, min_carries={min_carries}, exclude_ones_5={exclude_ones_5}"
            )
        width = rng.randint(width_lo, width_hi)
        hi = 10**width
        a, b = rng.randrange(hi), rng.randrange(hi)
        if exclude_ones_5 and (a % 10 == 5 or b % 10 == 5):
            continue
        c = count_carries(a, b, width)
        if max_carries is not None and c > max_carries:
            continue
        if min_carries is not None and c < min_carries:
            continue
        out.append(make_example(a, b, width, out_width))
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stats(rows: list[dict]) -> dict:
    carries = [r["meta"]["carries"] for r in rows]
    widths = sorted({r["meta"]["width"] for r in rows})
    return {
        "n": len(rows),
        "widths": widths,
        "carry_mean": round(sum(carries) / max(1, len(carries)), 4),
        "carry_max": max(carries) if carries else 0,
        "max_text_len": max((len(r["text"]) for r in rows), default=0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument(
        "--split",
        choices=["iid", "length", "digit", "carry", "carry_wide"],
        required=True,
    )
    ap.add_argument("--n_train", type=int, default=100_000)
    ap.add_argument("--n_val", type=int, default=5_000)
    ap.add_argument("--n_test", type=int, default=5_000)
    ap.add_argument("--train_width_lo", type=int, default=1)
    ap.add_argument("--train_width_hi", type=int, default=3)
    ap.add_argument("--test_width_lo", type=int, default=None)
    ap.add_argument("--test_width_hi", type=int, default=None)
    ap.add_argument("--out_width", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    tw_lo, tw_hi = args.train_width_lo, args.train_width_hi
    ew_lo = args.test_width_lo if args.test_width_lo is not None else tw_lo
    ew_hi = args.test_width_hi if args.test_width_hi is not None else tw_hi

    if args.out_width < max(tw_hi, ew_hi) + 1:
        raise SystemExit(
            f"out_width={args.out_width} too small for width {max(tw_hi, ew_hi)}; need >= {max(tw_hi, ew_hi) + 1}"
        )

    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ow = args.out_width

    if args.split == "iid":
        train = sample(args.n_train, tw_lo, tw_hi, ow, rng)
        val = sample(args.n_val, tw_lo, tw_hi, ow, rng)
        test = sample(args.n_test, ew_lo, ew_hi, ow, rng)

    elif args.split == "length":
        # Train narrow, test wide. This is the whole point.
        train = sample(args.n_train, tw_lo, tw_hi, ow, rng)
        val = sample(args.n_val, tw_lo, tw_hi, ow, rng)
        test = sample(args.n_test, ew_lo, ew_hi, ow, rng)

    elif args.split == "digit":
        # No 5 in the ones place during training; test includes it.
        train = sample(args.n_train, tw_lo, tw_hi, ow, rng, exclude_ones_5=True)
        val = sample(args.n_val, tw_lo, tw_hi, ow, rng, exclude_ones_5=True)
        test = sample(args.n_test, tw_lo, tw_hi, ow, rng)

    elif args.split == "carry":
        train = sample(args.n_train, tw_lo, tw_hi, ow, rng, max_carries=1)
        val = sample(args.n_val, tw_lo, tw_hi, ow, rng, max_carries=1)
        test = sample(args.n_test, tw_lo, tw_hi, ow, rng, min_carries=3)

    elif args.split == "carry_wide":
        train = sample(args.n_train, tw_lo, tw_hi, ow, rng, max_carries=1)
        val = sample(args.n_val, tw_lo, tw_hi, ow, rng, max_carries=1)
        test = sample(args.n_test, ew_lo, ew_hi, ow, rng, min_carries=4)

    else:
        raise ValueError(args.split)

    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    write_jsonl(out / "test.jsonl", test)

    meta = {
        "split": args.split,
        "generator": "structure1b",
        "out_width": ow,
        "train_widths": [tw_lo, tw_hi],
        "test_widths": [ew_lo, ew_hi],
        "seed": args.seed,
        "train": stats(train),
        "val": stats(val),
        "test": stats(test),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
