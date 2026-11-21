"""
H4 Stage 2: offline CPT on 3-operand addition with 50% replay.

Starts from the OBSERVE-1 meta-trained checkpoint. Half of every batch is new
3-operand data (at most 1 carry), half is the original 2-operand distribution.
The query answer is the only unmasked target; demo text is context.

The held-out composition (3-operand, all 3 columns carrying) is NOT evaluated
here. Only in-distribution validation is logged, so the step budget cannot be
tuned on the test. Run eval/h4_eval.py after this finishes.

Usage:
  python train/cpt_h4.py `
      --ckpt kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
      --h4 data/h4_xfer --replay data/observe1_xfer `
      --steps 2000 --out runs/h4_cpt_s1337
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model.gpt import GPT, GPTConfig  # noqa: E402
from ckpt_utils import save_checkpoint  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def encode_item(item: dict, c2i: dict[str, int]) -> tuple[list[int], list[int]]:
    prompt = [c2i[c] for c in item["prompt"]]
    answer = [c2i[c] for c in item["answer"] + "\n"]
    ids = prompt + answer
    x = ids[:-1]
    y = ids[1:]
    mask_len = max(0, len(prompt) - 1)
    y = [-100] * mask_len + y[mask_len:]
    return x, y


def collate(batch: list[dict], c2i: dict[str, int], block_size: int
            ) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for item in batch:
        x, y = encode_item(item, c2i)
        xs.append(x[:block_size])
        ys.append(y[:block_size])
    T = max(len(x) for x in xs)
    X = torch.zeros((len(xs), T), dtype=torch.long)
    Y = torch.full((len(xs), T), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, : len(x)] = torch.tensor(x)
        Y[i, : len(y)] = torch.tensor(y)
    return X, Y


class Cycle:
    """Shuffled cycle over a list; reshuffles when exhausted."""

    def __init__(self, n: int, rng: random.Random):
        self.n = n
        self.rng = rng
        self.order: list[int] = []
        self.pos = 0

    def take(self, k: int) -> list[int]:
        out = []
        while len(out) < k:
            if self.pos >= len(self.order):
                self.order = list(range(self.n))
                self.rng.shuffle(self.order)
                self.pos = 0
            take = min(k - len(out), len(self.order) - self.pos)
            out.extend(self.order[self.pos : self.pos + take])
            self.pos += take
        return out


@torch.no_grad()
def exact_rows(model: GPT, c2i: dict[str, int], i2c: dict[int, str], rows: list[dict],
               device: str, limit: int, max_new: int = 6) -> float:
    model.eval()
    newline = c2i.get("\n")
    ok = 0
    n = min(limit, len(rows))
    for r in rows[:n]:
        ids = [c2i[c] for c in r["prompt"]]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        for _ in range(max_new):
            logits, _ = model(idx[:, -model.cfg.block_size:])
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            if nxt == newline:
                break
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            if idx.shape[1] >= model.cfg.block_size:
                break
        pred = "".join(i2c[int(i)] for i in idx[0, len(ids):].tolist())
        ok += int(pred == r["answer"])
    model.train()
    return ok / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--h4", type=str, default="data/h4_xfer")
    ap.add_argument("--replay", type=str, default="data/observe1_xfer")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--replay_frac", type=float, default=0.5)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_limit", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["config"])
    chars = ck["chars"]
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}

    h4 = load_jsonl(Path(args.h4) / "train.jsonl")
    h4_val = load_jsonl(Path(args.h4) / "val.jsonl")
    replay = load_jsonl(Path(args.replay) / "train.jsonl")
    replay_val = load_jsonl(Path(args.replay) / "val.jsonl")
    print(f"h4 train {len(h4):,}  h4 val {len(h4_val):,}  "
          f"replay train {len(replay):,}  replay val {len(replay_val):,}")

    torch.manual_seed(args.seed)
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    rng = random.Random(args.seed)
    h4_cycle = Cycle(len(h4), rng)
    replay_cycle = Cycle(len(replay), rng)
    n_replay = int(round(args.batch_size * args.replay_frac))
    n_h4 = args.batch_size - n_replay

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * t))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics: list[dict] = []
    t0 = time.time()

    for step in range(args.steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr

        batch = [h4[i] for i in h4_cycle.take(n_h4)] + [replay[i] for i in replay_cycle.take(n_replay)]
        X, Y = collate(batch, c2i, cfg.block_size)
        X, Y = X.to(device), Y.to(device)

        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            _, loss = model(X, Y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 100 == 0 or step == args.steps - 1:
            dt = time.time() - t0
            print(f"step {step:5d} loss {loss.item():.4f} lr {lr:.2e} "
                  f"tok/s {X.numel() / max(dt, 1e-9):.0f}", flush=True)
            t0 = time.time()

        if step % args.eval_every == 0 or step == args.steps - 1:
            h4_acc = exact_rows(model, c2i, i2c, h4_val, device, args.eval_limit)
            rep_acc = exact_rows(model, c2i, i2c, replay_val, device, args.eval_limit)
            row = {"step": step, "train_loss": float(loss.item()), "lr": lr,
                   "h4_val_exact": round(h4_acc, 4), "replay_val_exact": round(rep_acc, 4)}
            metrics.append(row)
            print(f"EVAL step {step:5d} h4_val {h4_acc:.3f} replay_val {rep_acc:.3f}", flush=True)

        if args.save_every and step > 0 and step % args.save_every == 0:
            save_checkpoint(out / f"ckpt_step{step}.pt", model, chars=chars,
                            step=step, extra={"cpt": vars(args)})

    save_checkpoint(out / "ckpt.pt", model, chars=chars, step=args.steps,
                    extra={"cpt": vars(args)})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"saved {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
