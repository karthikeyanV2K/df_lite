"""Is the P0.4 bare-prompt (k=0) failure a BASE-IDENTIFIABILITY problem?

A bare query "942+456+266=" does not determine its base: the operand digits only
give a lower bound (base > max digit), so several bases in 3..16 are feasible
and each gives a different 4-digit sum. A demo line removes the ambiguity (its
answer is only valid in the true base), so a k>=1 prompt identifies the task
where a k=0 prompt does not.

This script measures, on the val split:
  - accuracy by true base, for k=0 and k=1
  - how many bases are feasible for each row
  - which base the prediction is consistent with (the model's implied base)

Usage:
  python scripts/p04_k0_base.py --ckpt runs/p04_cpt_s1337/ckpt.pt --data data/p04_xfer
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from p03_eval import predict  # noqa: E402


def feasible_bases(operand_strs: list[str]) -> list[int]:
    maxd = 0
    for s in operand_strs:
        for ch in s:
            v = int(ch, 36)
            maxd = max(maxd, v)
    return [b for b in range(3, 17) if b > maxd]


def fmt(n: int, base: int, width: int) -> str:
    digits = "0123456789ABCDEF"
    out = ""
    for _ in range(width):
        out = digits[n % base] + out
        n //= base
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/p04_xfer")
    ap.add_argument("--split", default="val.jsonl")
    ap.add_argument("--per_k", type=int, default=400)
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
    buckets: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        k = r["meta"]["n_demos"]
        if len(buckets[k]) < args.per_k:
            buckets[k].append(r)

    out = {}
    for k in (0, 1, 2, 6):
        rs = buckets.get(k, [])
        if not rs:
            continue
        by_base = defaultdict(lambda: [0, 0])
        implied = Counter()
        nfeas = Counter()
        exact = 0
        for r in rs:
            m = r["meta"]
            base = m["base"]
            a, b, c = m["a"], m["b"], m["c"]
            pred = predict(model, c2i, i2c, r["prompt"], newline)
            ok = pred == r["answer"]
            exact += ok
            by_base[base][0] += ok
            by_base[base][1] += 1
            last = r["prompt"].splitlines()[-1]
            ops = last.split("=")[0].split("+")
            fb = feasible_bases(ops)
            nfeas[len(fb)] += 1
            hit = [x for x in fb if fmt(a + b + c, x, 4) == pred]
            implied[hit[0] if hit else -1] += 1
        n = len(rs)
        print(f"=== k={k}  n={n}  exact {exact / n:.4f}")
        print("    accuracy by true base: " + "  ".join(
            f"{bb}:{v[0]}/{v[1]}" for bb, v in sorted(by_base.items())))
        print(f"    feasible-base count distribution: {dict(sorted(nfeas.items()))}")
        print(f"    base implied by the prediction: {dict(sorted(implied.items()))}")
        out[k] = {
            "n": n, "exact": exact / n,
            "by_base": {str(bb): {"n": v[1], "exact": v[0] / v[1]} for bb, v in sorted(by_base.items())},
            "feasible_counts": dict(sorted(nfeas.items())),
            "implied_base": {str(bb): v for bb, v in sorted(implied.items())},
        }
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
