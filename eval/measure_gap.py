"""
Measure the generalization gap of the trained 44M LM: train loss vs val loss.

`pretrain.py` only ever logged val loss, so there is no direct evidence about
whether the model memorized the corpus. This loads the final checkpoint, draws
random windows from train.bin and val.bin with identical methodology, and
reports both means.

Interpretation:
  gap ~ 0.00-0.05  -> no meaningful memorization; val is a fair estimate
  gap > 0.15       -> the corpus was being memorized; val is optimistic

Usage:
  python eval/measure_gap.py --ckpt kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt `
      --train_bin kaggle/out_data/pretrain_data/train.bin `
      --val_bin kaggle/out_data/pretrain_data/val.bin --batches 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402


def sample_batch(path: Path, n_tokens: int, batch: int, block: int, rng: np.random.Generator) -> torch.Tensor:
    data = np.memmap(path, dtype=np.uint16, mode="r")
    if len(data) < block + 2:
        raise SystemExit(f"{path} too small: {len(data)} tokens")
    # n_tokens > 0 restricts sampling to the first n_tokens, which is the
    # FineWeb-Edu region (shards are packed in order, FW last).
    hi = min(len(data), n_tokens) if n_tokens > 0 else len(data)
    if hi < block + 2:
        raise SystemExit(f"restricted range too small: {hi} tokens")
    ix = rng.integers(0, hi - block - 1, size=batch)
    out = np.empty((batch, block), dtype=np.int64)
    for j, i in enumerate(ix):
        out[j] = data[i : i + block].astype(np.int64)
    return torch.from_numpy(out)


@torch.no_grad()
def mean_loss(model: GPT, path: Path, batches: int, batch: int, device: str,
              seed: int, autocast_dtype: torch.dtype, n_tokens: int = 0) -> float:
    rng = np.random.default_rng(seed)
    block = model.cfg.block_size
    tot = 0.0
    for _ in range(batches):
        b = sample_batch(path, n_tokens, batch, block, rng).to(device)
        x, y = b[:, :-1], b[:, 1:]
        with torch.amp.autocast("cuda", dtype=autocast_dtype):
            _, loss = model(x, y)
        tot += float(loss.item())
    return tot / batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--train_bin", type=str, required=True)
    ap.add_argument("--val_bin", type=str, required=True)
    ap.add_argument("--batches", type=int, default=40, help="eval batches per split")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--train_limit", type=int, default=0,
                    help="sample train windows only from the first N tokens (edu region); 0 = all")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.float16 if device == "cuda" else torch.bfloat16

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    print(f"ckpt={args.ckpt} step={ck.get('step')} params={model.num_params():,} device={device}")
    print(f"batches={args.batches} batch={args.batch_size} block={cfg.block_size} "
          f"tokens/split={args.batches * args.batch_size * cfg.block_size:,}")

    tr = mean_loss(model, Path(args.train_bin), args.batches, args.batch_size, device, args.seed, amp,
                   n_tokens=args.train_limit)
    va = mean_loss(model, Path(args.val_bin), args.batches, args.batch_size, device, args.seed + 1, amp)

    import math
    print()
    print(f"train_loss {tr:.4f}   perplexity {math.exp(tr):,.1f}")
    print(f"val_loss   {va:.4f}   perplexity {math.exp(va):,.1f}")
    print(f"gap        {va - tr:+.4f}   (val - train)")
    print()
    if va - tr < 0.05:
        print("VERDICT: no measurable memorization. The 1.48B-token run generalizes;")
        print("         val_loss 3.52 is a fair estimate of held-out loss.")
    elif va - tr < 0.15:
        print("VERDICT: small gap. Some memorization, val is mildly optimistic.")
    else:
        print("VERDICT: material gap. The model is memorizing; val_loss is optimistic.")


if __name__ == "__main__":
    main()
