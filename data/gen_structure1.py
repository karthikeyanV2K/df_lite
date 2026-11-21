"""
STRUCTURE-1 data generator.

Generates 3-digit addition examples with four splits:
  iid            random pairs, same distribution train/test
  digit_position train excludes ones-digit 5; test includes it
  carry          train has <=1 carry; test has 3 carries
  length         train is 3-digit; test is 4-digit

Format: 123+456=0579
The answer is zero-padded to width+1 digits so digit positions align.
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


def make_example(a: int, b: int, width: int) -> dict:
    ans = a + b
    aw = width + 1
    prompt = f"{a:0{width}d}+{b:0{width}d}="
    answer = f"{ans:0{aw}d}"
    return {
        "prompt": prompt,
        "answer": answer,
        "text": prompt + answer,
        "meta": {
            "a": a,
            "b": b,
            "width": width,
            "carries": count_carries(a, b, width),
            "ones_a": a % 10,
            "ones_b": b % 10,
        },
    }


def sample_iid(n: int, width: int, rng: random.Random) -> list[dict]:
    hi = 10**width
    return [make_example(rng.randrange(hi), rng.randrange(hi), width) for _ in range(n)]


def sample_digit_position(n: int, width: int, rng: random.Random, exclude_ones_5: bool) -> list[dict]:
    hi = 10**width
    out: list[dict] = []
    guard = 0
    while len(out) < n:
        guard += 1
        if guard > n * 200:
            raise RuntimeError("could not sample enough digit-position examples")
        a, b = rng.randrange(hi), rng.randrange(hi)
        if exclude_ones_5 and (a % 10 == 5 or b % 10 == 5):
            continue
        out.append(make_example(a, b, width))
    return out


def sample_carry(n: int, width: int, rng: random.Random, max_carries: int | None, exact_carries: int | None) -> list[dict]:
    hi = 10**width
    out: list[dict] = []
    guard = 0
    while len(out) < n:
        guard += 1
        if guard > n * 1000:
            raise RuntimeError("could not sample enough carry examples")
        ex = make_example(rng.randrange(hi), rng.randrange(hi), width)
        c = ex["meta"]["carries"]
        if max_carries is not None and c > max_carries:
            continue
        if exact_carries is not None and c != exact_carries:
            continue
        out.append(ex)
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stats(rows: list[dict]) -> dict:
    carries = [r["meta"]["carries"] for r in rows]
    return {
        "n": len(rows),
        "carry_mean": sum(carries) / max(1, len(carries)),
        "carry_max": max(carries) if carries else 0,
        "width": rows[0]["meta"]["width"] if rows else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--split", choices=["iid", "digit_position", "carry", "length"], required=True)
    ap.add_argument("--n_train", type=int, default=100_000)
    ap.add_argument("--n_val", type=int, default=5_000)
    ap.add_argument("--n_test", type=int, default=5_000)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    if args.split == "iid":
        train = sample_iid(args.n_train, args.width, rng)
        val = sample_iid(args.n_val, args.width, rng)
        test = sample_iid(args.n_test, args.width, rng)
    elif args.split == "digit_position":
        train = sample_digit_position(args.n_train, args.width, rng, exclude_ones_5=True)
        val = sample_digit_position(args.n_val, args.width, rng, exclude_ones_5=True)
        test = sample_digit_position(args.n_test, args.width, rng, exclude_ones_5=False)
    elif args.split == "carry":
        train = sample_carry(args.n_train, args.width, rng, max_carries=1, exact_carries=None)
        val = sample_carry(args.n_val, args.width, rng, max_carries=1, exact_carries=None)
        test = sample_carry(args.n_test, args.width, rng, max_carries=None, exact_carries=3)
    elif args.split == "length":
        train = sample_iid(args.n_train, args.width, rng)
        val = sample_iid(args.n_val, args.width, rng)
        test = sample_iid(args.n_test, args.width + 1, rng)
    else:
        raise ValueError(args.split)

    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    write_jsonl(out / "test.jsonl", test)

    meta = {
        "split": args.split,
        "width_train": args.width,
        "width_test": args.width + 1 if args.split == "length" else args.width,
        "seed": args.seed,
        "train": stats(train),
        "val": stats(val),
        "test": stats(test),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
