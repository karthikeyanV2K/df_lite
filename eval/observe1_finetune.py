"""
OBSERVE-1, Arm A: how many observations of the missing composition does
repetition training need?

Background: the carry model (runs/control_structure1_carry_s1337) is perfect on
<=1 carry and scores 0.000 on 3-carry, because `carry_in=1 and carry_out=1`
never appears in its training distribution.

This script measures, for k = 0, 1, 5, 10, 100, 1000:
  - take k fresh 3-carry examples (never drawn from the test set)
  - fine-tune a fresh copy of the frozen model on them
  - score exact match on the held-out 3-carry test set
  - also score the original <=1-carry validation set, to detect forgetting

The k=0 row is the untouched deficit. Everything above it is the cost of
closing the gap by repetition.

Usage:
  python eval/observe1_finetune.py --ckpt runs/control_structure1_carry_s1337/ckpt.pt `
      --ks 0 1 5 10 100 1000 --eval_limit 300
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402
from train.train import CharTokenizer, encode_item, make_collate, autocast_ctx, make_scaler  # noqa: E402


def count_carries(a: int, b: int, width: int) -> int:
    carry, n = 0, 0
    for i in range(width):
        s = (a // (10**i)) % 10 + (b // (10**i)) % 10 + carry
        carry = 1 if s >= 10 else 0
        n += carry
    return n


def sample_deficit(n: int, width: int, rng: random.Random, banned: set[tuple[int, int]]) -> list[dict]:
    """Fresh examples whose carry chain is at least 2 deep — the missing region."""
    out: list[dict] = []
    hi = 10**width
    guard = 0
    while len(out) < n:
        guard += 1
        if guard > n * 5000:
            break
        a, b = rng.randrange(hi), rng.randrange(hi)
        if (a, b) in banned:
            continue
        c = count_carries(a, b, width)
        if c < 2:
            continue
        ans = a + b
        prompt = f"{a:0{width}d}+{b:0{width}d}="
        answer = f"{ans:0{width + 1}d}"
        out.append({"prompt": prompt, "answer": answer, "text": prompt + answer})
    return out


@torch.no_grad()
def exact_match(model: GPT, tok: CharTokenizer, items: list[dict], device: str, limit: int) -> float:
    model.eval()
    newline = tok.stoi.get("\n")
    ok = 0
    for item in items[:limit]:
        ids = tok.encode(item["prompt"])
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=12, temperature=0.0, stop_token=newline)
        gen = tok.decode(out[0, len(ids):].tolist()).split("\n")[0]
        ok += int(gen == item["answer"])
    return ok / max(1, min(limit, len(items)))


def finetune(
    base_state: dict,
    cfg: GPTConfig,
    tok: CharTokenizer,
    examples: list[dict],
    steps: int,
    lr: float,
    device: str,
    use_amp: bool,
    seed: int,
) -> GPT:
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    model.load_state_dict(base_state)
    model.train()

    collate = make_collate(tok, cfg.block_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = make_scaler(use_amp)

    bs = max(1, min(len(examples), 32))
    for step in range(steps):
        batch = [examples[(step * bs + i) % len(examples)] for i in range(bs)]
        x, y = collate(batch)
        x, y = x.to(device), y.to(device)
        with autocast_ctx(use_amp):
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
    ap.add_argument("--data", type=str, default="data/structure1_carry")
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 1, 5, 10, 100, 1000])
    ap.add_argument("--steps_per_k", type=int, default=300, help="fine-tune steps per k")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--replay_n", type=int, default=0,
                    help="mix this many in-distribution examples into every fine-tune batch pool")
    ap.add_argument("--eval_limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    tok = CharTokenizer(ckpt["chars"])
    base_state = ckpt["model"]

    data = Path(args.data)
    test_items = [json.loads(l) for l in (data / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [json.loads(l) for l in (data / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Observation pool must not contain any test pair.
    banned = {(int(json.loads(l)["meta"]["a"]), int(json.loads(l)["meta"]["b"])) for l in (data / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

    rng = random.Random(args.seed)
    width = test_items[0]["meta"]["width"]
    max_k = max(args.ks)
    pool = sample_deficit(max_k, width, rng, banned)

    replay: list[dict] = []
    if args.replay_n > 0:
        train_items = [json.loads(l) for l in (data / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        replay = rng.sample(train_items, min(args.replay_n, len(train_items)))
        print(f"replay pool: {len(replay)} in-distribution examples mixed into fine-tuning")
    print(f"observation pool: {len(pool)} examples with >=2 chained carries (width {width})")

    print()
    header = f"{'k':>6} {'steps':>6} {'3carry':>8} {'val(<=1)':>9} {'sec':>6}"
    print(header)
    print("-" * len(header))

    results = []
    for k in args.ks:
        t0 = time.time()
        if k == 0:
            model = GPT(cfg).to(device)
            model.load_state_dict(base_state)
            used_steps = 0
        else:
            obs = pool[:k] + replay
            model = finetune(base_state, cfg, tok, obs, args.steps_per_k, args.lr, device, use_amp, args.seed)
            used_steps = args.steps_per_k

        acc_test = exact_match(model, tok, test_items, device, args.eval_limit)
        acc_val = exact_match(model, tok, val_items, device, min(100, args.eval_limit))
        dt = time.time() - t0
        print(f"{k:>6} {used_steps:>6} {acc_test:>8.4f} {acc_val:>9.4f} {dt:>6.1f}", flush=True)
        results.append({"k": k, "steps": used_steps, "test_exact": acc_test, "val_exact": acc_val, "seconds": round(dt, 1)})

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print()
    print("Reading: k=0 is the untouched deficit. The k where 3-carry recovers is the")
    print("number of observations repetition needs to learn a composition it never saw.")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
