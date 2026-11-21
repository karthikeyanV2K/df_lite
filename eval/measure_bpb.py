"""
Compute bits-per-byte (BPB) — the metric the original plan specified, and that
the 44M run never reported.

BPB = (sum of token cross-entropies in nats) / (sum of UTF-8 bytes) / ln(2)

Token byte counts come from the tokenizer's own vocabulary. This tokenizer is
character-level BPE, so a token's byte length is the UTF-8 length of its string.
Special tokens (EOT) count as zero bytes and are excluded from both sums.

Reports train (first N tokens, edu) and val, so the number is comparable to the
loss gap measured separately.

Usage:
  python eval/measure_bpb.py --ckpt kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt `
      --train_bin kaggle/out_data/pretrain_data/train.bin `
      --val_bin kaggle/out_data/pretrain_data/val.bin `
      --tokenizer kaggle/out_data/pretrain_data/tokenizer.json --batches 20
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


def token_bytes(tok, vocab_size: int) -> np.ndarray:
    eot = tok.token_to_id("<|eot|>")
    out = np.zeros(vocab_size, dtype=np.int64)
    for i in range(vocab_size):
        if eot is not None and i == eot:
            out[i] = 0
            continue
        s = tok.id_to_token(i)
        out[i] = len(s.encode("utf-8")) if s is not None else 0
    return out


@torch.no_grad()
def compute_bpb(model: GPT, path: Path, limit: int, batches: int, batch: int,
                device: str, seed: int, byt: np.ndarray) -> tuple[float, float, int]:
    data = np.memmap(path, dtype=np.uint16, mode="r")
    hi = min(len(data), limit) if limit > 0 else len(data)
    block = model.cfg.block_size
    rng = np.random.default_rng(seed)
    nats = 0.0
    nbytes = 0
    ntok = 0
    for _ in range(batches):
        ix = rng.integers(0, hi - block - 1, size=batch)
        arr = np.stack([data[i : i + block].astype(np.int64) for i in ix])
        b = torch.from_numpy(arr).to(device)
        x, y = b[:, :-1], b[:, 1:]
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logits, _ = model(x)
        logits = logits.float()
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
        )
        nats += float(ce.sum().item())
        nbytes += int(byt[y.reshape(-1).cpu().numpy()].sum())
        ntok += y.numel()
    bpb = (nats / max(1, nbytes)) / math.log(2)
    return bpb, nats / max(1, ntok), nbytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--train_bin", type=str, required=True)
    ap.add_argument("--val_bin", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, required=True)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--train_limit", type=int, default=1_000_000_000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=str, default="runs/bpb_lm44m.json")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    byt = token_bytes(tok, cfg.vocab_size)
    print(f"ckpt step={ck.get('step')} params={model.num_params():,} "
          f"avg bytes/token {byt.mean():.3f}")

    out = {}
    for name, path, limit, seed in (
        ("train(edu)", Path(args.train_bin), args.train_limit, args.seed),
        ("val", Path(args.val_bin), 0, args.seed + 1),
    ):
        bpb, nats, nbytes = compute_bpb(model, path, limit, args.batches, args.batch_size, device, seed, byt)
        print(f"{name:<10} bpb {bpb:.4f}   nats/token {nats:.4f}   bytes {nbytes:,}")
        out[name] = {"bpb": round(bpb, 4), "nats_per_token": round(nats, 4), "bytes": nbytes}

    out["ckpt"] = args.ckpt
    out["step"] = int(ck.get("step", -1))
    out["params"] = int(model.num_params())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
