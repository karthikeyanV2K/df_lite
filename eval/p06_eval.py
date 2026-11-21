"""
P0.6 evaluator: the broad retention battery on the old 2-operand task.

Every checkpoint (3 OBSERVE-1 base + 9 CPT arms) is scored on the same 16
cells x 300 fresh rows:

  k0 k1 k2 k3 k5 k8     base 10, 3-carry queries, natural demos
  strat_c0..c3         base 10, exact-carry queries, k=3 demos
  base6 base7 base12 base16   the full row rewritten in base B, natural mix
  ctl_wrong            k=8 queries, demo answers off by +1
  ctl_capped           k=8 queries, demos with <=1 carry

Greedy, up to 6 new characters, stop at newline. Block 128; max prompt 112.

Usage:
  python eval/p06_eval.py `
      --ckpts h5_cpt_s1337=runs/h5_cpt_s1337/ckpt.pt `
      --data data/p06_retention --limit 300 `
      --out runs/p06_eval/h5_cpt_s1337.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model.gpt import GPT, GPTConfig  # noqa: E402
from batchgen import generate_greedy  # noqa: E402

CELLS = (["k0", "k1", "k2", "k3", "k5", "k8"]
         + [f"strat_c{c}" for c in (0, 1, 2, 3)]
         + ["base6", "base7", "base12", "base16"]
         + ["ctl_wrong", "ctl_capped"])


@torch.no_grad()
def predict(model: GPT, c2i: dict, i2c: dict, prompt: str, newline: int | None,
            max_new: int = 6) -> str:
    device = next(model.parameters()).device
    idx = torch.tensor([[c2i[c] for c in prompt]], dtype=torch.long, device=device)
    out: list[str] = []
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.cfg.block_size:])
        nxt = int(torch.argmax(logits[0, -1, :]).item())
        if nxt == newline:
            break
        out.append(i2c[nxt])
        idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        if idx.shape[1] >= model.cfg.block_size:
            break
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path")
    ap.add_argument("--data", default="data/p06_retention")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=32,
                    help="greedy batch; prompts are only batched at equal token "
                         "length, so outputs are batch-invariant")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)

    cells: dict[str, list[dict]] = {}
    for name in CELLS:
        rows = [json.loads(l) for l in
                (data / name / "test.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()]
        cells[name] = rows[: args.limit]

    out = {"data": str(data), "limit": args.limit, "cells": list(cells),
           "max_prompt": {n: max(len(r["prompt"]) for r in rows)
                          for n, rows in cells.items()},
           "models": {}}

    for spec in args.ckpts:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        c2i = {c: i for i, c in enumerate(ck["chars"])}
        i2c = {i: c for i, c in enumerate(ck["chars"])}
        newline = c2i.get("\n")
        print(f"\n=== {name} === {path} step={ck.get('step')}", flush=True)
        res = {}
        for cell in CELLS:
            rows = cells[cell]
            if args.batch_size > 1:
                seqs = [[c2i[c] for c in r["prompt"]] for r in rows]
                outs = generate_greedy(model, seqs, max_new=6, stop_id=newline,
                                       batch_size=args.batch_size)
                preds = ["".join(i2c[t] for t in seq) for seq in outs]
                correct = [int(p == r["answer"]) for p, r in zip(preds, rows)]
            else:
                preds, correct = [], []
                for r in rows:
                    p = predict(model, c2i, i2c, r["prompt"], newline)
                    preds.append(p)
                    correct.append(int(p == r["answer"]))
            res[cell] = {"n": len(rows), "exact": round(sum(correct) / len(correct), 4),
                         "correct": correct, "pred": preds}
            print(f"  {cell:<12} exact {res[cell]['exact']:.4f}", flush=True)
        out["models"][name] = {"path": path, "step": ck.get("step"), "results": res}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
