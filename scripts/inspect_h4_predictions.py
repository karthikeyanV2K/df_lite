"""Print a few H4 in-distribution predictions. Diagnostic only — never the held-out 3-carry test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data", type=str, default="data/h4_xfer/val.jsonl")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    chars = ck["chars"]
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i.get("\n")

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows[: args.n]:
        ids = [c2i[c] for c in r["prompt"]]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        for _ in range(6):
            logits, _ = model(idx[:, -model.cfg.block_size:])
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            if nxt == newline:
                break
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        pred = "".join(i2c[int(i)] for i in idx[0, len(ids):].tolist())
        print(f"base {r['meta']['base']:>2} carries {r['meta']['carries']} "
              f"| {r['prompt'].splitlines()[-1]} gold {r['answer']} pred {pred!r} "
              f"{'OK' if pred == r['answer'] else ''}")


if __name__ == "__main__":
    main()
