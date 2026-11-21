"""Diagnose H4: exact match, output format, per-position digit accuracy, per-carry.

Diagnostic only. Never touches test_k*/test.jsonl (the held-out composition).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402

DIGITS = "0123456789ABCDEF"


def load_rows(path: Path, limit: int) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
        if len(rows) >= limit:
            break
    return rows


@torch.no_grad()
def predict(model: GPT, c2i: dict[str, int], i2c: dict[int, str], prompt: str,
            newline: int, max_new: int = 5) -> str:
    device = next(model.parameters()).device
    ids = [c2i[c] for c in prompt]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.cfg.block_size:])
        nxt = int(torch.argmax(logits[0, -1, :]))
        if nxt == newline:
            break
        out.append(i2c[nxt])
        idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        if idx.shape[1] >= model.cfg.block_size:
            break
    return "".join(out)


def evaluate(model: GPT, chars: list[str], rows: list[dict], name: str) -> dict:
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i["\n"]

    exact = 0
    fmt_ok = 0
    pos_ok = [0] * 4
    pos_n = [0] * 4
    per_carry: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    per_base: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    for r in rows:
        pred = predict(model, c2i, i2c, r["prompt"], newline)
        gold = r["answer"]
        base = r["meta"]["base"]
        ok = pred == gold
        exact += ok
        fmt_ok += int(bool(pred) and all(c in DIGITS[:base] for c in pred))
        per_carry[r["meta"]["carries"]][0] += ok
        per_carry[r["meta"]["carries"]][1] += 1
        per_base[base][0] += ok
        per_base[base][1] += 1
        for i in range(4):
            pos_n[i] += 1
            if i < len(gold) and i < len(pred) and pred[i] == gold[i]:
                pos_ok[i] += 1

    n = len(rows)
    out = {
        "name": name,
        "n": n,
        "exact": round(exact / n, 4),
        "format_ok": round(fmt_ok / n, 4),
        "per_position": [round(pos_ok[i] / max(1, pos_n[i]), 4) for i in range(4)],
        "per_carry": {str(c): round(v[0] / v[1], 4) for c, v in sorted(per_carry.items())},
        "per_base": {str(b): round(v[0] / v[1], 4) for b, v in sorted(per_base.items())},
    }
    print(f"\n=== {name}  n={n} ===")
    print(f"exact        {out['exact']:.4f}")
    print(f"format_ok    {out['format_ok']:.4f}   (prediction is 4 valid digits in the base)")
    print("per-position " + "  ".join(f"p{i} {v:.3f}" for i, v in enumerate(out["per_position"])))
    print("per-carry    " + "  ".join(f"c{c} {v:.3f}(n={per_carry[int(c)][1]})"
                                      for c, v in out["per_carry"].items()))
    print("per-base     " + "  ".join(f"{b} {v:.2f}" for b, v in out["per_base"].items()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--data", type=str, default="data/h4_xfer")
    ap.add_argument("--split", type=str, default="val", choices=["val", "train"])
    ap.add_argument("--jsonl", type=str, default=None,
                    help="explicit jsonl path (e.g. a held-out test split)")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    path = Path(args.jsonl) if args.jsonl else Path(args.data) / f"{args.split}.jsonl"
    rows = load_rows(path, args.limit)
    result = evaluate(model, ck["chars"], rows, args.name)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
