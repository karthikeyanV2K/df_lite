"""
Is the matched fine-tune's collapse on easy queries forgetting, or a format shift?

`observe1_matched.py` fine-tunes on BARE 3-carry prompts, then evaluates BARE
easy prompts. The base model was meta-trained on prompts that always contained
demos, so the easy-bare score may collapse simply because bare prompts are out
of distribution — not because the old skill was overwritten.

This loads the same base checkpoint, runs the same k=8 fine-tune, and evaluates
four cells:

  easy, demos     easy, bare     hard, demos     hard, bare

Reading:
  easy-demos stays high  -> no forgetting; the collapse was format
  easy-demos drops       -> real forgetting of the demo-conditioned skill
  hard-demos stays high  -> the selection ability survives fine-tuning

Usage:
  python eval/observe1_forgetting.py `
      --ckpt kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
      --k 8 --steps 300
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402

DIGITS = "0123456789ABCDEF"


def fmt(n: int, base: int, width: int) -> str:
    s = ""
    for _ in range(width):
        s = DIGITS[n % base] + s
        n //= base
    return s


def carries(a: int, b: int, base: int, width: int) -> int:
    carry = n = 0
    for i in range(width):
        s = (a // (base ** i)) % base + (b // (base ** i)) % base + carry
        carry = 1 if s >= base else 0
        n += carry
    return n


def sample_pairs(n: int, rng: random.Random, min_c: int, max_c: int) -> list[tuple[int, int]]:
    out = []
    while len(out) < n:
        a, b = rng.randrange(1000), rng.randrange(1000)
        if min_c <= carries(a, b, 10, 3) <= max_c:
            out.append((a, b))
    return out


def demo_text(pairs: list[tuple[int, int]]) -> str:
    return "".join(f"{a:03d}+{b:03d}={a + b:04d}\n" for a, b in pairs)


def build(pairs: list[tuple[int, int]], demos: list[tuple[int, int]] | None) -> list[dict]:
    rows = []
    for a, b in pairs:
        p = (demo_text(demos) if demos else "") + f"{a:03d}+{b:03d}="
        rows.append({"prompt": p, "answer": f"{a + b:04d}"})
    return rows


@torch.no_grad()
def exact_match(model: GPT, chars: list[str], rows: list[dict], device: str) -> float:
    model.eval()
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i.get("\n")
    ok = 0
    for r in rows:
        ids = [c2i[c] for c in r["prompt"]]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        for _ in range(12):
            logits, _ = model(idx[:, -model.cfg.block_size:])
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            if nxt == newline:
                break
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            if idx.shape[1] >= model.cfg.block_size:
                break
        pred = "".join(i2c[int(i)] for i in idx[0, len(ids):].tolist())
        ok += int(pred == r["answer"])
    return ok / max(1, len(rows))


def finetune(base_state: dict, cfg: GPTConfig, chars: list[str], examples: list[str],
             steps: int, lr: float, device: str, seed: int) -> GPT:
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    model.load_state_dict(base_state)
    model.train()
    c2i = {c: i for i, c in enumerate(chars)}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    bs = max(1, min(len(examples), 32))
    for step in range(steps):
        batch = [examples[(step * bs + i) % len(examples)] for i in range(bs)]
        seqs = [[c2i[c] for c in s] for s in batch]
        L = max(len(s) for s in seqs)
        x = torch.zeros((len(seqs), L - 1), dtype=torch.long)
        y = torch.full((len(seqs), L - 1), -100, dtype=torch.long)
        for j, s in enumerate(seqs):
            x[j, : len(s) - 1] = torch.tensor(s[:-1])
            y[j, : len(s) - 1] = torch.tensor(s[1:])
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["config"])
    chars = ck["chars"]
    base_state = ck["model"]

    rng = random.Random(args.seed)
    train_pairs = sample_pairs(args.k, rng, 2, 3)
    demos = sample_pairs(8, random.Random(args.seed + 1), 2, 3)
    easy = sample_pairs(args.n_eval, random.Random(args.seed + 2), 0, 1)
    hard = sample_pairs(args.n_eval, random.Random(args.seed + 3), 3, 3)

    examples = [f"{a:03d}+{b:03d}={a + b:04d}\n" for a, b in train_pairs]
    print(f"fine-tune: k={args.k} bare 3-carry examples, {args.steps} steps, lr={args.lr}")
    model = finetune(base_state, cfg, chars, examples, args.steps, args.lr, device, args.seed)

    cells = [
        ("easy, demos", build(easy, demos)),
        ("easy, bare", build(easy, None)),
        ("hard, demos", build(hard, demos)),
        ("hard, bare", build(hard, None)),
    ]
    print(f"\n{'cell':<14} {'exact':>7}")
    print("-" * 24)
    out = {}
    for name, rows in cells:
        acc = exact_match(model, chars, rows, device)
        out[name] = round(acc, 4)
        print(f"{name:<14} {acc:>7.4f}")

    print("\nFrozen base reference: easy+demos 1.000, hard+demos 0.968, hard+bare 0.000")
    print("If easy+demos stays near 1.0, the collapse was a format shift, not forgetting.")
    Path("runs/observe1_forgetting.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
