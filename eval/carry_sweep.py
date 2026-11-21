"""
Carry-composition sweep.

The STRUCTURE-1 carry result was a cliff: 100% at <=1 carry, 0% at 3 carries.
A single point cannot tell you whether composition degrades smoothly or falls
off a cliff, so this measures every carry count.

For each target carry count c in 0..width:
  sample fresh 3-digit pairs with exactly c carries
  generate answers greedily
  report exact match and per-digit accuracy

Usage:
  python eval/carry_sweep.py --ckpt runs/control_carry_s1337/ckpt.pt --n 300
  python eval/carry_sweep.py --ckpt runs/smoke_iid/ckpt.pt --n 300
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.eval_ckpt import generate_answers  # noqa: E402
from model.gpt import GPT, GPTConfig  # noqa: E402


def count_carries(a: int, b: int, width: int) -> int:
    carry = 0
    n = 0
    for i in range(width):
        s = (a // (10**i)) % 10 + (b // (10**i)) % 10 + carry
        carry = 1 if s >= 10 else 0
        n += carry
    return n


def sample_with_carries(c: int, width: int, n: int, rng: random.Random) -> list[tuple[int, int]]:
    hi = 10**width
    out: list[tuple[int, int]] = []
    guard = 0
    while len(out) < n:
        guard += 1
        if guard > n * 5000:
            break
        a, b = rng.randrange(hi), rng.randrange(hi)
        if count_carries(a, b, width) == c:
            out.append((a, b))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--n", type=int, default=300, help="examples per carry count")
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--out_width", type=int, default=None, help="defaults to width+1")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--show", type=int, default=0, help="print this many examples per carry bucket")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    char_to_id = {c: i for i, c in enumerate(ckpt["chars"])}
    out_width = args.out_width if args.out_width is not None else args.width + 1
    rng = random.Random(args.seed)

    print(f"ckpt={args.ckpt}")
    print(f"width={args.width} out_width={out_width} n_per_bucket={args.n}")
    print()
    header = f"{'carries':>8} {'n':>5} {'exact':>8}  per-digit (ones -> high)"
    print(header)
    print("-" * len(header))

    for c in range(args.width + 1):
        pairs = sample_with_carries(c, args.width, args.n, rng)
        if not pairs:
            print(f"{c:>8} {0:>5} {'n/a':>8}")
            continue
        prompts = [f"{a:0{args.width}d}+{b:0{args.width}d}=" for a, b in pairs]
        golds = [f"{(a + b):0{out_width}d}" for a, b in pairs]
        preds = generate_answers(model, char_to_id, prompts, device)

        exact = sum(int(p == g) for p, g in zip(preds, golds)) / len(pairs)
        per_pos_ok = [0] * out_width
        for p, g in zip(preds, golds):
            for i in range(out_width):
                pc = p[len(p) - 1 - i] if len(p) - 1 - i >= 0 else None
                gc = g[len(g) - 1 - i] if len(g) - 1 - i >= 0 else None
                per_pos_ok[i] += int(pc == gc)
        digit_acc = [round(ok / len(pairs), 3) for ok in per_pos_ok]
        print(f"{c:>8} {len(pairs):>5} {exact:>8.4f}  {digit_acc}")

        if args.show:
            for i in range(min(args.show, len(pairs))):
                mark = "ok " if preds[i] == golds[i] else "BAD"
                print(f"         [{mark}] {prompts[i]}{preds[i]}   (gold {golds[i]})")

    print()
    print("Interpretation:")
    print("  exact stays high while carries do not chain -> the model handles carry-in")
    print("  exact collapses as soon as two carries must chain -> composition gap")


if __name__ == "__main__":
    main()
