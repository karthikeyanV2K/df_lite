"""Diagnose the P0.4 k=0 failure mode: 3-operand attempt vs 2-operand fallback.

For each bare-prompt (k=0) row, parse the operands in the row's base and
classify the model's prediction:

  exact3          prediction equals a+b+c
  two_operand     prediction equals a+b   (the model ignored one operand)
  off_by_one      prediction is exactly one below the true 3-operand sum
  other           something else

Also reports the width of the prediction and the digit-position error profile.

Usage:
  python scripts/p04_k0_mechanism.py --ckpt runs/p04_cpt_s1337/ckpt.pt --data data/p04_xfer
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from p03_eval import predict  # noqa: E402


def parse_int(s: str, base: int):
    try:
        return int(s, base)
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/p04_xfer")
    ap.add_argument("--split", default="val.jsonl")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    c2i = {c: i for i, c in enumerate(ck["chars"])}
    i2c = {i: c for i, c in enumerate(ck["chars"])}
    newline = c2i.get("\n")

    rows = [json.loads(l) for l in (Path(args.data) / args.split).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["meta"]["n_demos"] == args.k][: args.n]

    kinds = Counter()
    widths = Counter()
    pos_errors = Counter()
    examples = []
    n = 0
    for r in rows:
        m = r["meta"]
        base = m["base"]
        a, b, c = m["a"], m["b"], m["c"]
        gold = r["answer"]
        pred = predict(model, c2i, i2c, r["prompt"], newline)
        n += 1
        widths[len(pred)] += 1
        pi = parse_int(pred, base) if len(pred) == len(gold) else None
        gi = parse_int(gold, base)
        s3, s2 = a + b + c, a + b
        if pred == gold:
            kinds["exact3"] += 1
        elif pi is not None and gi is not None:
            if pi == s2:
                kinds["two_operand_a_plus_b"] += 1
            elif pi == s2 + c:
                kinds["two_operand_b_plus_c"] += 1
            elif pi == s3 - 1:
                kinds["off_by_one_low"] += 1
            elif pi == s3 + 1:
                kinds["off_by_one_high"] += 1
            elif pi < gi:
                kinds["undercount_other"] += 1
            else:
                kinds["overcount_other"] += 1
            if len(pred) == len(gold):
                for i, (pc, gc) in enumerate(zip(pred, gold)):
                    if pc != gc:
                        pos_errors[f"pos{i}"] += 1
        else:
            kinds["unparseable_or_width_mismatch"] += 1
        if len(examples) < 8 and pred != gold:
            examples.append({"a": a, "b": b, "c": c, "base": base, "gold": gold, "pred": pred,
                             "sum3": s3, "sum2": s2})

    print(f"model {args.ckpt}  split {args.split}  k={args.k}  n={n}")
    for k, v in kinds.most_common():
        print(f"  {k:<32} {v:>5}  {v / n:.3f}")
    print("  prediction widths:", dict(widths))
    print("  digit positions wrong:", dict(sorted(pos_errors.items())))
    for e in examples:
        print("   ", e)
    if args.out:
        Path(args.out).write_text(json.dumps({
            "ckpt": args.ckpt, "split": args.split, "k": args.k, "n": n,
            "kinds": dict(kinds), "widths": dict(widths),
            "pos_errors": dict(pos_errors), "examples": examples,
        }, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
