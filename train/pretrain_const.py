"""
Pretrain a language model on packed tokens (train.bin / val.bin, uint16).

This is the Stage C path: plain next-token modelling on real web text, as opposed
to the STRUCTURE-1 arithmetic canary which used masked prompts.

Features:
  - memmap loading: a 2B-token corpus is 4 GB and never enters RAM
  - single GPU or DDP (torchrun --nproc_per_node=2) across both Kaggle T4s
  - fp16 AMP + GradScaler (T4 is Turing: no bf16)
  - resumable checkpoints (--save_every / --resume) sized for the 12 h session cap
  - z-loss, cosine schedule, grad clip

Usage (Kaggle, 2x T4):
  !cd dflite && torchrun --standalone --nproc_per_node=2 train/pretrain.py \
      --data /kaggle/input/<dataset> --out runs/lm44m_s1 \
      --n_layer 11 --n_head 8 --n_embd 512 --block_size 1024 \
      --batch_size 64 --steps 15000 --lr 6e-4 --save_every 500 --device cuda

THIS FILE IS GENERATED - DO NOT EDIT IT.

    python scripts/make_pretrain_const.py

It is train/pretrain.py with exactly one functional change: the learning-rate
schedule can be held CONSTANT instead of following the cosine. That is the
P8c control arm (P8C_PREREG.json): the same model, the same corpus, the same
tokens, the same batch, the same seed, the same optimiser and the same data
stream as P8, with the learning rate held at 6.0e-05 (the floor the
45,000-step cosine finished at) from the resume point to step 61,035.

With `--lr_schedule cosine` (the default) this file behaves EXACTLY like
train/pretrain.py. The launch gate for P8c diffs the two files and fails if
anything other than the registered patches differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402


def setup_dist(cuda_ok: bool = True, dist_url: str = "") -> tuple[int, int, str]:
    """Return (rank, world_size, device). Falls back to single process.

    `cuda_ok=False` (explicit --device cpu) forces the gloo/CPU path even when
    GPUs are present, which is how the DDP + resume logic is smoke-tested on a
    machine with a GPU but no permission to use it. `dist_url` (e.g. a
    file:// rendezvous) overrides env:// master discovery for such tests.
    """
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
        if cuda_ok and torch.cuda.is_available():
            torch.cuda.set_device(local)
            torch.distributed.init_process_group(backend="nccl",
                                                 timeout=timedelta(minutes=5))
            return rank, world, f"cuda:{local}"
        if dist_url:
            torch.distributed.init_process_group(backend="gloo",
                                                 init_method=dist_url,
                                                 rank=rank, world_size=world,
                                                 timeout=timedelta(minutes=5))
        else:
            torch.distributed.init_process_group(backend="gloo",
                                                 timeout=timedelta(minutes=5))
        return rank, world, "cpu"
    if not cuda_ok:
        return 0, 1, "cpu"
    return 0, 1, "cuda" if torch.cuda.is_available() else "cpu"


class PackedCorpus:
    def __init__(self, path: Path, block_size: int):
        # Raw uint16 binary (written with file.write(bytes)), NOT .npy format.
        # np.load would refuse it; np.memmap is the correct reader.
        arr = np.memmap(path, dtype=np.uint16, mode="r")
        self.tokens = arr
        self.n = int(arr.shape[0])
        self.block_size = block_size
        if self.n < block_size + 1:
            raise SystemExit(f"{path} has only {self.n} tokens, too few for block_size {block_size}")

    def batch(self, bs: int, rng: np.random.Generator) -> torch.Tensor:
        """Random contiguous windows, shape (bs, block_size+1), as int64."""
        hi = self.n - self.block_size - 1
        starts = rng.integers(0, hi, size=bs)
        out = np.empty((bs, self.block_size + 1), dtype=np.int64)
        for i, s in enumerate(starts):
            out[i] = self.tokens[s : s + self.block_size + 1].astype(np.int64)
        return torch.from_numpy(out)


def get_lr(step: int, total: int, base: float, warmup: int,
           schedule: str = "cosine") -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    if schedule == "const_floor":
        # The P8c control arm: the learning rate is held CONSTANT at `base`.
        # `base` is the constant value itself (6.0e-05 in P8c), NOT a peak
        # that decays to a floor - so the name of the mode says exactly what
        # it does.
        return base
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="dir containing train.bin, val.bin, meta.json")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--n_layer", type=int, default=11)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=512)
    ap.add_argument("--block_size", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--z_loss", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=64, help="per GPU, per micro-step")
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient-accumulation micro-steps per optimizer step; "
                         "the effective batch is batch_size * accum * world")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--lr_schedule", type=str, default="cosine",
                    choices=["cosine", "const_floor"],
                    help="the learning-rate schedule: 'cosine' anneals from "
                         "--lr to 0.1*--lr over --steps (the original "
                         "behaviour); 'const_floor' holds --lr CONSTANT "
                         "after the warmup, and --lr IS then the constant "
                         "value. P8c's control arm uses const_floor with "
                         "--lr 6e-05.")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--grad_checkpoint", action="store_true",
                    help="activation checkpointing: the >300M-on-16GB path "
                         "(P4 prereg); slower per step, objective unchanged")
    ap.add_argument("--max_minutes", type=float, default=0.0,
                    help="stop cleanly and checkpoint after this many minutes (0 = unlimited); "
                         "the cosine schedule still targets --steps, so a resumed run is continuous")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dist_url", type=str, default="",
                    help="override the env:// rendezvous (smoke tests use a "
                         "file:// store; Kaggle torchrun leaves this empty)")
    ap.add_argument("--tokenizer", type=str, default="",
                    help="record this tokenizer file's sha256 in every saved "
                         "checkpoint, so eval/p3_eval.py verifies the read "
                         "uses the model's own tokenizer")
    args = ap.parse_args()

    rank, world, device = setup_dist(cuda_ok=(args.device != "cpu"),
                                     dist_url=args.dist_url)
    is_main = rank == 0
    amp_dtype = torch.float16 if device.startswith("cuda") else torch.float32

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8")) if (data / "meta.json").exists() else {}
    vocab_size = int(meta.get("vocab_size", 16384))

    torch.manual_seed(args.seed + rank)
    rng = np.random.default_rng(args.seed + rank)

    cfg = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        z_loss_weight=args.z_loss,
    )
    model = GPT(cfg).to(device)
    model.grad_checkpoint = args.grad_checkpoint
    nparams = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f"rank={rank} world={world} device={device} params={nparams:,} vocab={vocab_size}", flush=True)

    raw_model = model
    if world > 1:
        if device.startswith("cuda"):
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[int(device.split(":")[-1])])
        else:
            model = torch.nn.parallel.DistributedDataParallel(model)

    decay, no_decay = [], []
    for name, p in raw_model.named_parameters():
        (no_decay if (p.ndim < 2 or "tok_emb" in name) else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    def find(name: str) -> Path:
        exact = data / name
        if exact.exists():
            return exact
        hits = sorted(data.rglob(name))
        if hits:
            return hits[0]
        alt = sorted(data.rglob(name + ".npy"))
        if alt:
            return alt[0]
        raise SystemExit(f"could not find {name} under {data}")

    train_corpus = PackedCorpus(find("train.bin"), args.block_size)
    val_corpus = PackedCorpus(find("val.bin"), args.block_size)
    if is_main:
        print(f"train={train_corpus.n:,} tokens  val={val_corpus.n:,} tokens", flush=True)

    tok_meta = None
    if args.tokenizer:
        h = hashlib.sha256()
        with open(args.tokenizer, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        tok_meta = {"file": args.tokenizer, "sha256": h.hexdigest(),
                    "vocab_size": vocab_size}
        if is_main:
            print(f"tokenizer sha256 {tok_meta['sha256'][:12]}... recorded in checkpoints",
                  flush=True)

    metrics: list[dict] = []
    ckpt_path = out / "ckpt.pt"
    rng_path = out / f"rng_rank{rank}.pt"
    # Clean-stop handshake (see the loop). Rank 0 publishes the step to stop
    # at; every rank stops at exactly that step. A stale marker from an
    # earlier session must never end this one, so rank 0 clears it before the
    # first step.
    stop_marker = out / "STOP_AT"
    STOP_MARGIN = 50
    if is_main:
        try:
            stop_marker.unlink()
        except FileNotFoundError:
            pass

    def save_rng() -> None:
        """Per-rank RNG state, so a resumed session continues its own data
        stream instead of restarting it. Each rank writes its own tiny file
        next to rank 0's checkpoint; no cross-rank sync is needed because the
        streams are independent by construction (seed + rank)."""
        torch.save({"torch": torch.get_rng_state(),
                    "numpy": rng.bit_generator.state}, rng_path)

    def save(step_now: int, extra: dict | None = None) -> None:
        # Atomic: a session killed mid-write must never leave a truncated
        # checkpoint as the only resume point.
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "model": raw_model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "config": asdict(cfg),
                "step": step_now,
                "metrics": metrics,
                **({"tokenizer": tok_meta} if tok_meta else {}),
                **(extra or {}),
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    start = 0
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start = int(ck.get("step", 0))
        metrics = list(ck.get("metrics", []))
        if rng_path.exists():
            st = torch.load(rng_path, map_location="cpu", weights_only=False)
            torch.set_rng_state(st["torch"])
            rng.bit_generator.state = st["numpy"]
        if is_main:
            print(f"resumed at step {start} (rng restored: {rng_path.exists()})",
                  flush=True)
        if world > 1:
            torch.distributed.barrier()

    autocast = lambda: torch.amp.autocast("cuda", dtype=amp_dtype) if device.startswith("cuda") else nullcontext()

    @torch.no_grad()
    def val_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        for _ in range(args.eval_batches):
            batch = val_corpus.batch(args.batch_size, rng).to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            with autocast():
                _, loss = model(x, y)
            tot += float(loss.item())
            n += 1
        model.train()
        return tot / max(1, n)

    t0 = time.time()
    last_log_t = t0
    model.train()
    step = start
    if start == 0:
        # EVERY rank runs this forward. A rank-0-only forward used to offset
        # the two ranks' NCCL collective sequences (DDP syncs parameters on
        # its first forward), so rank 0's first training all-reduce paired
        # with a different op on rank 1. The probe survived it because the
        # mismatched ops had the same size; the first 1-element collective
        # turned it into a 10-minute watchdog timeout (kernel v5).
        vl0 = val_loss()
        if is_main:
            print(f"initial val_loss {vl0:.4f}", flush=True)

    while step < args.steps:
        # Clean stop WITHOUT a collective: issuing an NCCL op on the default
        # stream while DDP's reducer stream is in flight let the two ranks
        # pair different operations and deadlocked the first long run
        # (kernel v5: rank 1 stuck 600 s in a 1-element broadcast). Rank 0
        # instead publishes `step + STOP_MARGIN` in a file; every rank reads
        # it and leaves the loop at exactly that step, so no rank can block
        # in an all-reduce alone. DDP keeps the ranks within one step, so a
        # 50-step margin is never consumed by skew.
        if args.max_minutes:
            if is_main and not stop_marker.exists() \
                    and (time.time() - t0) / 60.0 > args.max_minutes:
                stop_at = step + STOP_MARGIN
                tmp_marker = stop_marker.with_suffix(".tmp")
                tmp_marker.write_text(str(stop_at), encoding="utf-8")
                os.replace(tmp_marker, stop_marker)
                print(f"time budget {args.max_minutes} min reached at step {step}; "
                      f"stopping at step {stop_at} (resume with --resume)",
                      flush=True)
            if stop_marker.exists():
                stop_at = int(stop_marker.read_text(encoding="utf-8").strip())
                if step >= stop_at:
                    if is_main:
                        print(f"stop marker reached at step {step}; "
                              f"checkpointing and stopping cleanly", flush=True)
                    break

        lr = get_lr(step, args.steps, args.lr, args.warmup,
                    args.lr_schedule)
        for g in opt.param_groups:
            g["lr"] = lr

        # Gradient accumulation: each optimizer step still sees the registered
        # effective batch (batch_size * accum * world tokens per step). The
        # micro-batch exists only to keep the activation set inside a 15 GB T4
        # (P4 probe v2: 16x1024 activations alone reached 14.24 GB before the
        # loss was computed).
        opt.zero_grad(set_to_none=True)
        loss_value = 0.0
        for micro in range(args.accum):
            batch = train_corpus.batch(args.batch_size, rng).to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            sync_ctx = (model.no_sync()
                        if (world > 1 and micro < args.accum - 1)
                        else nullcontext())
            with sync_ctx:
                with autocast():
                    _, loss = model(x, y)
                scaler.scale(loss / args.accum).backward()
            loss_value += float(loss.detach()) / args.accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        step += 1

        if is_main and step % args.log_every == 0:
            now = time.time()
            dt = max(now - last_log_t, 1e-9)
            last_log_t = now
            tok_s = (args.batch_size * args.block_size * world * args.accum
                     * args.log_every / dt)
            print(f"step {step:6d}/{args.steps} loss {loss_value:.4f} lr {lr:.2e} tok/s {tok_s:,.0f}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            # All ranks, for the same collective-order reason as the initial
            # val above. Only rank 0 records and prints.
            vl = val_loss()
            if is_main:
                metrics.append({"step": step, "val_loss": vl, "lr": lr})
                print(f"EVAL step {step:6d} val_loss {vl:.4f}", flush=True)

        if args.save_every and step % args.save_every == 0:
            if is_main:
                save(step)
            save_rng()

    # Every rank computes the final val loss (both ranks must be inside the
    # DDP forward together), but only rank 0 writes the checkpoint and the
    # authoritative result.json. Before this fix rank 1 referenced an unbound
    # `vl` here and crashed at the end of every DDP run.
    vl = val_loss()
    save_rng()
    if is_main:
        save(step, {"final_val_loss": vl})
        (out / "result.json").write_text(
            json.dumps({"steps": step, "val_loss": vl, "params": nparams,
                        "tokens_seen": step * args.batch_size * args.accum
                        * args.block_size * world}, indent=2),
            encoding="utf-8",
        )
        print(f"DONE val_loss {vl:.4f} steps {step}", flush=True)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
