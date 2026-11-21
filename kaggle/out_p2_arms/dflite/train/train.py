"""
Train the STRUCTURE-1 control model.

Two data paths:
  packed  (fast)  <data>/packed/*.npy produced by data/prepare.py
  jsonl   (slow)  parse + tokenize every step; kept for quick experiments

Example:
  python train/train.py --data data/s1b_length --out runs/control_length_s1337 ^
    --n_layer 4 --n_head 4 --n_embd 256 --block_size 32 ^
    --batch_size 128 --steps 3000 --lr 1e-3 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402


class CharTokenizer:
    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"chars": self.chars}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["chars"])


class JsonlDataset(Dataset):
    def __init__(self, path: str | Path):
        self.items = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def encode_item(item: dict, tok: CharTokenizer) -> tuple[list[int], list[int]]:
    prompt = tok.encode(item["prompt"])
    answer = tok.encode(item["answer"] + "\n")
    ids = prompt + answer
    x = ids[:-1]
    y = ids[1:]
    mask_len = max(0, len(prompt) - 1)
    y = [-100] * mask_len + y[mask_len:]
    return x, y


def make_collate(tok: CharTokenizer, block_size: int):
    def collate(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for item in batch:
            x, y = encode_item(item, tok)
            xs.append(x[:block_size])
            ys.append(y[:block_size])
        T = max(len(x) for x in xs)
        X = torch.zeros((len(xs), T), dtype=torch.long)
        Y = torch.full((len(xs), T), -100, dtype=torch.long)
        for i, (x, y) in enumerate(zip(xs, ys)):
            X[i, : len(x)] = torch.tensor(x, dtype=torch.long)
            Y[i, : len(y)] = torch.tensor(y, dtype=torch.long)
        return X, Y

    return collate


class PackedData:
    """In-memory tensors; a batch is one gather instead of B JSON parses."""

    def __init__(self, packed_dir: Path, device: str):
        man = json.loads((packed_dir / "manifest.json").read_text(encoding="utf-8"))
        self.seq_len = int(man["block_size"])
        self.names = list(man["splits"].keys())
        self.X: dict[str, torch.Tensor] = {}
        self.Y: dict[str, torch.Tensor] = {}
        for name in self.names:
            x = np.load(packed_dir / f"{name}.tokens.npy").astype(np.int64)
            y = np.load(packed_dir / f"{name}.targets.npy").astype(np.int64)
            self.X[name] = torch.from_numpy(x)
            self.Y[name] = torch.from_numpy(y)
        self.device = device

    def rand_batch(self, split: str, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.X[split].shape[0]
        idx = torch.randint(0, n, (batch_size,))
        return self.X[split][idx].to(self.device, non_blocking=True), self.Y[split][idx].to(self.device, non_blocking=True)

    def iter_batches(self, split: str, batch_size: int):
        n = self.X[split].shape[0]
        for start in range(0, n, batch_size):
            sl = slice(start, min(start + batch_size, n))
            yield self.X[split][sl].to(self.device, non_blocking=True), self.Y[split][sl].to(self.device, non_blocking=True)


def autocast_ctx(use_amp: bool):
    if use_amp:
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def make_scaler(use_amp: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    except (TypeError, AttributeError):
        return torch.cuda.amp.GradScaler(enabled=use_amp)


def get_lr(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def eval_loss_packed(model: GPT, data: PackedData, split: str, max_batches: int = 50) -> float:
    model.eval()
    total, count = 0.0, 0
    for i, (x, y) in enumerate(data.iter_batches(split, 256)):
        if i >= max_batches:
            break
        with autocast_ctx(data.device == "cuda"):
            _, loss = model(x, y)
        total += float(loss.item())
        count += 1
    model.train()
    return total / max(1, count)


@torch.no_grad()
def eval_loss(model: GPT, loader: DataLoader, device: str, max_batches: int = 50) -> float:
    model.eval()
    total, count = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with autocast_ctx(device == "cuda"):
            _, loss = model(x, y)
        total += float(loss.item())
        count += 1
    model.train()
    return total / max(1, count)


@torch.no_grad()
def eval_exact(model: GPT, tok: CharTokenizer, items: list[dict], device: str, limit: int = 100) -> float:
    model.eval()
    newline = tok.stoi.get("\n")
    correct, total = 0, 0
    for item in items[:limit]:
        prompt = tok.encode(item["prompt"])
        idx = torch.tensor([prompt], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=12, temperature=0.0, stop_token=newline)
        gen = tok.decode(out[0, len(prompt) :].tolist()).split("\n")[0]
        correct += int(gen == item["answer"])
        total += 1
    model.train()
    return correct / max(1, total)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="directory with train.jsonl / val.jsonl / test.jsonl")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--block_size", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_limit", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=0, help="save a resumable checkpoint every N steps (0 = only at the end)")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<out>/ckpt.pt if it exists")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    use_amp = (device == "cuda") and (not args.no_amp)

    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data)
    packed_dir = data_dir / "packed"
    packed = PackedData(packed_dir, device) if (packed_dir / "manifest.json").exists() else None

    if packed is not None:
        tok = CharTokenizer.load(packed_dir / "vocab.json")
        # RoPE table must cover the full sequence, including generated answer tokens.
        block_size = max(args.block_size, packed.seq_len)
    else:
        train_ds = JsonlDataset(data_dir / "train.jsonl")
        val_ds = JsonlDataset(data_dir / "val.jsonl")
        test_ds = JsonlDataset(data_dir / "test.jsonl")
        tok = CharTokenizer.from_text("".join(item["text"] + "\n" for item in train_ds.items))
        block_size = args.block_size

    tok.save(out / "vocab.json")

    cfg = GPTConfig(
        vocab_size=len(tok.chars),
        block_size=block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    print(f"device={device} amp={use_amp} vocab={cfg.vocab_size} params={model.num_params():,} packed={packed is not None}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    scaler = make_scaler(use_amp)

    metrics: list[dict] = []
    ckpt_path = out / "ckpt.pt"

    def save_checkpoint(step_now: int, test_loss: float | None, test_acc: float | None) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "config": asdict(cfg),
                "chars": tok.chars,
                "step": step_now,
                "metrics": metrics,
                "test_loss": test_loss,
                "test_exact": test_acc,
            },
            ckpt_path,
        )

    start_step = 0
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if isinstance(ck.get("opt"), dict):
            opt.load_state_dict(ck["opt"])
        if isinstance(ck.get("scaler"), dict):
            scaler.load_state_dict(ck["scaler"])
        start_step = int(ck.get("step", 0))
        if isinstance(ck.get("metrics"), list):
            metrics = list(ck["metrics"])
        print(f"resumed from {ckpt_path} at step {start_step}", flush=True)

    if packed is None:
        collate = make_collate(tok, block_size)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, collate_fn=collate, num_workers=0)

    # Items for exact-match evaluation always come from the JSONL, never the packed tensors.
    val_items = [json.loads(line) for line in (data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    test_items = [json.loads(line) for line in (data_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    step = start_step
    t_start = time.time()
    model.train()
    t_step = time.time()

    def make_batch() -> tuple[torch.Tensor, torch.Tensor]:
        return packed.rand_batch("train", args.batch_size)

    while step < args.steps:
        train_iter = None if packed is not None else iter(train_loader)
        while step < args.steps:
            if packed is not None:
                x, y = make_batch()
            else:
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    break
                x, y = x.to(device), y.to(device)

            lr = get_lr(step, args.steps, args.lr, args.warmup)
            for group in opt.param_groups:
                group["lr"] = lr

            with autocast_ctx(use_amp):
                _, loss = model(x, y)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1

            if step % args.log_every == 0:
                now = time.time()
                dt = max(now - t_step, 1e-9)
                t_step = now
                print(
                    f"step {step:5d} loss {loss.item():.4f} lr {lr:.2e} "
                    f"steps/s {args.log_every / dt:.1f} tok/s {x.numel() * args.log_every / dt:.0f}",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                if packed is not None:
                    vl = eval_loss_packed(model, packed, "val")
                else:
                    vl = eval_loss(model, val_loader, device)
                acc = eval_exact(model, tok, val_items, device, args.eval_limit)
                row = {"step": step, "train_loss": float(loss.item()), "val_loss": vl, "val_exact": acc, "lr": lr}
                metrics.append(row)
                print(f"EVAL step {step:5d} val_loss {vl:.4f} val_exact {acc:.3f}", flush=True)

            if args.save_every and step % args.save_every == 0:
                save_checkpoint(step, None, None)

    if packed is not None:
        test_loss = eval_loss_packed(model, packed, "test")
    else:
        test_loader = DataLoader(JsonlDataset(data_dir / "test.jsonl"), batch_size=args.batch_size, shuffle=False, collate_fn=make_collate(tok, block_size))
        test_loss = eval_loss(model, test_loader, device)
    test_acc = eval_exact(model, tok, test_items, device, limit=min(500, len(test_items)))
    print(f"TEST loss {test_loss:.4f} exact {test_acc:.3f}", flush=True)

    save_checkpoint(step, test_loss, test_acc)
    (out / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in metrics) + "\n", encoding="utf-8")
    (out / "result.json").write_text(
        json.dumps({"test_loss": test_loss, "test_exact": test_acc, "params": model.num_params(), "steps": step}, indent=2),
        encoding="utf-8",
    )
    print(f"saved {out / 'ckpt.pt'}", flush=True)


if __name__ == "__main__":
    main()
