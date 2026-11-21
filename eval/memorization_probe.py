"""
Direct memorization test for the 44M LM: can it reproduce training text verbatim?

The train/val loss gap is indirect. This asks the behavioral question: given a
64-token prefix, does the model reproduce the true 32-token continuation more
often when that prefix came from train.bin than when it came from val.bin?

Metrics per split:
  token_acc   fraction of the 32 generated tokens that match the truth
  exact       fraction of windows where all 32 match
  ce          teacher-forced cross-entropy of the true continuation (nats/token)

If the model memorized, train will beat val by a wide margin. If it learned a
distribution, the two will be close, because both splits are English text.

Usage:
  python eval/memorization_probe.py `
      --ckpt kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt `
      --train_bin kaggle/out_data/pretrain_data/train.bin `
      --val_bin kaggle/out_data/pretrain_data/val.bin `
      --n 100 --prompt_len 64 --gen_len 32
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402


def windows(path: Path, n: int, prompt_len: int, gen_len: int, limit: int,
            seed: int) -> np.ndarray:
    data = np.memmap(path, dtype=np.uint16, mode="r")
    hi = min(len(data), limit) if limit > 0 else len(data)
    span = prompt_len + gen_len
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, hi - span - 1, size=n)
    return np.stack([data[s : s + span].astype(np.int64) for s in starts])


@torch.no_grad()
def probe(model: GPT, data: np.ndarray, prompt_len: int, gen_len: int,
          device: str) -> dict:
    model.eval()
    tok_ok = exact = 0
    ce_tot = 0.0
    for row in data:
        prompt = torch.tensor(row[:prompt_len], dtype=torch.long, device=device)[None]
        truth = row[prompt_len : prompt_len + gen_len]
        idx = prompt
        gen = []
        for _ in range(gen_len):
            logits, _ = model(idx[:, -model.cfg.block_size:])
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            gen.append(nxt)
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        tok_ok += sum(int(g == int(t)) for g, t in zip(gen, truth))
        exact += int(all(int(g) == int(t) for g, t in zip(gen, truth)))

        # Teacher-forced CE over the continuation only. Feed the full window
        # shifted by one, then average the last gen_len positions.
        x = torch.tensor(row[:-1], dtype=torch.long, device=device)[None]
        y = torch.tensor(row[1:], dtype=torch.long, device=device)[None]
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logits, _ = model(x)
        logits = logits.float()
        per_tok = torch.nn.functional.cross_entropy(
            logits[0].reshape(-1, logits.shape[-1]), y[0], reduction="none"
        )
        ce_tot += float(per_tok[-gen_len:].mean().item())

    n = len(data)
    return {
        "n": n,
        "token_acc": tok_ok / (n * gen_len),
        "exact": exact / n,
        "ce": ce_tot / n,
        "ppl": math.exp(ce_tot / n),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--train_bin", type=str, required=True)
    ap.add_argument("--val_bin", type=str, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--prompt_len", type=int, default=64)
    ap.add_argument("--gen_len", type=int, default=32)
    ap.add_argument("--train_limit", type=int, default=1_000_000_000,
                    help="sample train from the first N tokens (edu region)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=str, default="runs/memorization_probe.json")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"ckpt step={ck.get('step')} params={model.num_params():,}")

    tr = windows(Path(args.train_bin), args.n, args.prompt_len, args.gen_len, args.train_limit, args.seed)
    va = windows(Path(args.val_bin), args.n, args.prompt_len, args.gen_len, 0, args.seed + 1)

    rt = probe(model, tr, args.prompt_len, args.gen_len, device)
    rv = probe(model, va, args.prompt_len, args.gen_len, device)

    print(f"\n{'split':<8} {'n':>5} {'token_acc':>10} {'exact':>8} {'ce':>8} {'ppl':>8}")
    for name, r in (("train", rt), ("val", rv)):
        print(f"{name:<8} {r['n']:>5} {r['token_acc']:>10.4f} {r['exact']:>8.4f} {r['ce']:>8.4f} {r['ppl']:>8.2f}")

    gap = rt["token_acc"] - rv["token_acc"]
    print(f"\ntrain - val token_acc: {gap:+.4f}")
    if gap > 0.15:
        verdict = "memorization"
        print("VERDICT: memorization. Train prefixes are reproduced far better than val.")
    elif gap > 0.05:
        verdict = "mild"
        print("VERDICT: mild memorization signal; treat val as slightly optimistic.")
    else:
        verdict = "none"
        print("VERDICT: no behavioral memorization. The model learned a distribution, not the file.")

    out = {
        "ckpt": args.ckpt,
        "step": int(ck.get("step", -1)),
        "params": int(model.num_params()),
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "train": rt,
        "val": rv,
        "gap_token_acc": round(gap, 4),
        "verdict": verdict,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
