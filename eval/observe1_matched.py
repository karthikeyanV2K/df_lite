"""
OBSERVE-1 audit: repetition vs observation on the SAME meta-trained prior.

The published comparison was:
  Arm A  fine-tune the carry-only model on k 3-carry examples   -> 1000 needed
  Arm C  meta-trained model, k in-context base-10 demos         -> 8 enough

Those models have different priors. Arm A must ACQUIRE the composition; Arm C
only has to TRANSFER it into base 10 from the other 14 bases. That is not a
matched comparison, and the "100x" headline depends on it.

This script gives repetition the same prior: start from the Arm C checkpoint,
fine-tune on k bare 3-carry base-10 examples, then score the same held-out
3-carry queries. Same information (k observed answers), same starting weights,
same architecture. The only difference is where the k examples live: weights
or context.

  obs(k)      frozen, k demos in the prompt          (published Arm C curve)
  rep(k)      k examples in the weights, bare prompt
  rep(1000)   reproduction of Arm A's sample cost on this prior

Usage:
  python eval/observe1_matched.py `
      --ckpt kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
      --ks 1 3 8 100 1000 --steps 300 --eval_limit 300
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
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


def sample_hard(n: int, rng: random.Random, width: int = 3, min_c: int = 2) -> list[tuple[int, int]]:
    out = []
    hi = 10 ** width
    while len(out) < n:
        a, b = rng.randrange(hi), rng.randrange(hi)
        if carries(a, b, 10, width) >= min_c:
            out.append((a, b))
    return out


def text_of(a: int, b: int, width: int = 3) -> str:
    return f"{fmt(a, 10, width)}+{fmt(b, 10, width)}={fmt(a + b, 10, width + 1)}\n"


def encode(tok: dict[int, str], s: str) -> list[int]:
    return [tok[c] for c in s]


@torch.no_grad()
def exact_match(model: GPT, chars: list[str], rows: list[dict], limit: int, device: str) -> float:
    model.eval()
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i.get("\n")
    ok = 0
    for r in rows[:limit]:
        prompt = f"{r['meta']['a']:03d}+{r['meta']['b']:03d}="
        ids = [c2i[c] for c in prompt]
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
    return ok / max(1, min(limit, len(rows)))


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
        seqs = [encode(c2i, s) for s in batch]
        L = max(len(s) for s in seqs)
        x = torch.full((len(seqs), L - 1), 0, dtype=torch.long)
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
    ap.add_argument("--data", type=str, default="data/observe1_xfer")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 8, 100, 1000])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval_limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["config"])
    chars = ck["chars"]
    base_state = ck["model"]

    data = Path(args.data)
    hard = [json.loads(l) for l in (data / "test_k8" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hard = [r for r in hard if r["meta"]["carries"] >= 3]
    # test_k* files are all filtered to >=3 carries, so build the easy split:
    # base-10 queries with <=1 carry, used to detect forgetting.
    easy = []
    easy_rng = random.Random(args.seed + 99)
    while len(easy) < 300:
        a, b = easy_rng.randrange(1000), easy_rng.randrange(1000)
        if carries(a, b, 10, 3) <= 1:
            easy.append({"answer": fmt(a + b, 10, 4),
                         "meta": {"a": a, "b": b, "carries": carries(a, b, 10, 3)}})
    print(f"hard queries {len(hard)}, easy queries {len(easy)}")

    rng = random.Random(args.seed)
    pool = sample_hard(max(args.ks), rng)

    print(f"\n{'k':>6} {'steps':>6} {'hard_exact':>11} {'easy_exact':>11} {'sec':>6}")
    print("-" * 48)
    results = []
    for k in args.ks:
        t0 = time.time()
        examples = [text_of(a, b) for a, b in pool[:k]]
        model = finetune(base_state, cfg, chars, examples, args.steps, args.lr, device, args.seed)
        h = exact_match(model, chars, hard, args.eval_limit, device)
        e = exact_match(model, chars, easy, min(100, args.eval_limit), device)
        dt = time.time() - t0
        print(f"{k:>6} {args.steps:>6} {h:>11.4f} {e:>11.4f} {dt:>6.1f}", flush=True)
        results.append({"k": k, "steps": args.steps, "hard_exact": round(h, 4),
                        "easy_exact": round(e, 4), "seconds": round(dt, 1)})
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\nCompare against the published observation curve on the same prior:")
    print("  obs k=1 0.495 | k=3 0.884 | k=5 0.947 | k=8 0.968")
    print("If rep(k=8) is far below 0.968, the observation advantage survives a matched prior.")
    print("If rep(k=8) is close, the 100x headline was an artifact of unmatched priors.")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
