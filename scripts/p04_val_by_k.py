"""Per-k in-distribution read on the P0.4 VAL split (never the test split).

Used by the pilot's stopping rule: the aggregate h4_val mixes k=0..6 rows, so a
k=0 subset that fails drags the aggregate down even when the demo-conditioned
task was learned. This script disaggregates it.

Usage:
  python scripts/p04_val_by_k.py --ckpt runs/p04_cpt_s1337/ckpt.pt --data data/p04_xfer
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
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
    ap.add_argument("--split", default="val.jsonl")
    ap.add_argument("--per_k", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    chars = ck["chars"]
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i.get("\n")

    rows = [json.loads(l) for l in (Path(args.data) / args.split).read_text(encoding="utf-8").splitlines() if l.strip()]
    buckets: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        k = r["meta"]["n_demos"]
        if len(buckets[k]) < args.per_k:
            buckets[k].append(r)

    out = {}
    for k in sorted(buckets):
        ok = 0
        for r in buckets[k]:
            pred = predict(model, c2i, i2c, r["prompt"], newline)
            ok += int(pred == r["answer"])
        out[k] = {"n": len(buckets[k]), "exact": round(ok / len(buckets[k]), 4)}
        print(f"k={k}  n={len(buckets[k]):>4}  exact {ok / len(buckets[k]):.4f}", flush=True)
    overall = sum(v["exact"] * v["n"] for v in out.values()) / sum(v["n"] for v in out.values())
    print(f"\nmixed-k aggregate (sampled): {overall:.4f}")
    out["aggregate_sampled"] = round(overall, 4)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
