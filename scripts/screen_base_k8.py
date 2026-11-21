"""Base competence screen: OBSERVE-1 k=8 exact match (P2 manipulation check M0).

Purpose-built so the screen does NOT depend on the Phase-2 read set
(`data/p2_common`): it scores the base on the held-out 2-operand OBSERVE-1
task -- `data/observe1_xfer/test_k8`, restricted to queries with >= 3 chained
carries, first 500 rows -- which is exactly the "retention" cell that
`eval/h4_eval.py` computes, but without pulling in the whole ladder read.

The same script runs on the laptop and on Kaggle, so the screen is one code
path everywhere. Greedy decoding, so the number is deterministic given the
checkpoint and the device.

    python scripts/screen_base_k8.py --ckpt runs/observe1_s31415_12m/ckpt.pt
    python scripts/screen_base_k8.py --ckpt ... --out runs/p2_screen/x.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from batchgen import generate_greedy  # noqa: E402
from model.gpt import GPT, GPTConfig  # noqa: E402


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in
            path.read_text(encoding="utf-8").splitlines() if l.strip()]


@torch.no_grad()
def score(ckpt: Path, observe1: Path, limit: int, batch_size: int,
          device: str) -> dict:
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    c2i = {c: i for i, c in enumerate(ck["chars"])}
    i2c = {i: c for i, c in enumerate(ck["chars"])}
    newline = c2i.get("\n")

    rows = [r for r in load_rows(observe1 / "test_k8" / "test.jsonl")
            if r["meta"]["carries"] >= 3][:limit]
    seqs = [[c2i[c] for c in r["prompt"]] for r in rows]
    outs = generate_greedy(model, seqs, max_new=6, stop_id=newline,
                           batch_size=batch_size)
    preds = ["".join(i2c[t] for t in seq) for seq in outs]
    correct = [int(p == r["answer"]) for p, r in zip(preds, rows)]
    return {
        "ckpt": str(ckpt),
        "observe1": str(observe1),
        "n": len(rows),
        "limit": limit,
        "batch_size": batch_size,
        "k8_exact": round(sum(correct) / max(1, len(correct)), 4),
        "step": ck.get("step"),
        "params": sum(v.numel() for k, v in ck["model"].items()
                      if k != "lm_head.weight"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--observe1", default="data/observe1_xfer")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    res = score(ROOT / args.ckpt if not Path(args.ckpt).is_absolute()
                else Path(args.ckpt),
                ROOT / args.observe1 if not Path(args.observe1).is_absolute()
                else Path(args.observe1),
                args.limit, args.batch_size, device)
    print(json.dumps(res, indent=2))
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
