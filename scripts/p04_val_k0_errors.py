"""Inspect P0.4 k=0 predictions on the val split: exact, width, and examples."""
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/p04_xfer")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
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

    rows = [json.loads(l) for l in (Path(args.data) / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["meta"]["n_demos"] == args.k][: args.n]

    widths = Counter()
    exact = 0
    off_by_one = 0
    examples = []
    for r in rows:
        pred = predict(model, c2i, i2c, r["prompt"], newline)
        gold = r["answer"]
        widths[len(pred)] += 1
        exact += int(pred == gold)
        if len(pred) == len(gold) and pred.isdigit():
            try:
                off_by_one += int(abs(int(pred) - int(gold)) == 1)
            except ValueError:
                pass
        if len(examples) < 12 and pred != gold:
            examples.append({"prompt": r["prompt"].splitlines()[-1], "gold": gold, "pred": pred})
    n = len(rows)
    print(f"k={args.k} n={n}  exact {exact / n:.4f}  off-by-one {off_by_one / n:.4f}")
    print("prediction widths:", dict(widths))
    for e in examples:
        print("   ", e["prompt"], "gold", e["gold"], "pred", repr(e["pred"]))
    if args.out:
        Path(args.out).write_text(json.dumps({
            "k": args.k, "n": n, "exact": exact / n, "off_by_one": off_by_one / n,
            "widths": dict(widths), "examples": examples,
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
