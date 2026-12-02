"""CPT for the 44M BPE English base: BPE encode path (B1) + FineWeb replay (B3).

This is the Phase-3 training entry point. It differs from `train/cpt_h4.py`
(the 12M character-level CPT) in three ways, and each difference is forced by
the 44M substrate:

  B1  the 44M base is BPE, not character-level, so it has no `chars` key.
      Rows are encoded with the trained tokenizer (`tokenizer.json`), and the
      answer span is found by PREFIX ALIGNMENT: the prompt is encoded on its
      own and the answer starts at the first token where the two encodings
      disagree. BPE merges across the prompt/answer boundary, so a naive
      "encode the prompt, then append the answer" would train the model on
      token sequences that do not occur at inference.

  B3  the replay is not a jsonl of arithmetic rows but the FineWeb token
      stream: `train.bin` is a raw uint16 memmap of 2e9 tokens. It is sampled
      as random contiguous windows of `block_size` (the same PackedCorpus
      route the pretraining used), so the replay distribution is exactly the
      English distribution the base was trained on.

  B4  task rows have variable BPE lengths, so a mixed batch needs an attention
      padding mask (`pad_mask=True` means "real token"); the replay windows
      are exactly block_size long and need none.

MIXING RULE (fixed before any Phase-3 run, and registered in P3_PREREG.json):

  `--replay_frac_mode tokens` (default) splits the SUPERVISED TOKEN BUDGET:
  the replay contributes `replay_frac` of all supervised tokens and the task
  rows contribute the rest. With BPE, a replay window is 1024 tokens while a
  task row is tens of tokens, so a row-based 75% rule would hand ~99% of the
  tokens to English and starve the task. `--replay_frac_mode rows` keeps the
  literal row-wise rule of cpt_h4.py for comparison.

  The loss is the token-mean over the union of task answer tokens and replay
  tokens, plus the z-loss term (the same `z_loss_weight` the base was trained
  with -- B6: it is NOT changed during CPT) as a position-mean over the union.
  Task rows are supervised ONLY on the answer span; the prompt and the demo
  text are context.

Usage:
    python train/cpt_bpe.py \
        --ckpt kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt \
        --tokenizer kaggle/out_data/pretrain_data/tokenizer.json \
        --task data/p3_d1/train.jsonl --replay kaggle/out_data/pretrain_data \
        --steps 5000 --out runs/p3_d1_cpt_s777001
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from ckpt_utils import save_checkpoint  # noqa: E402
from batchgen import generate_greedy  # noqa: E402
from pretrain import PackedCorpus  # noqa: E402


# --------------------------------------------------------------------------
# B1: the BPE encode path
# --------------------------------------------------------------------------
class BpeCodec:
    """Encode task rows with the trained tokenizer and locate the answer span."""

    def __init__(self, tokenizer_path: str | Path):
        from tokenizers import Tokenizer  # imported late: only BPE runs need it
        self.path = Path(tokenizer_path)
        self.tok = Tokenizer.from_file(str(self.path))
        self.vocab_size = self.tok.get_vocab_size()

    def sha256(self) -> str:
        h = hashlib.sha256()
        with self.path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def encode_ids(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    def encode_row(self, prompt: str, answer: str) -> tuple[list[int], int]:
        """Return (token ids of prompt+answer, index of the first answer token).

        Prefix alignment: the prompt is encoded alone and the answer starts at
        the first position where the two token sequences disagree. If the
        prompt encoding is a prefix of the full encoding, the answer starts
        right after it. Either way no PROMPT token is ever supervised.
        """
        full = self.encode_ids(prompt + answer)
        pref = self.encode_ids(prompt)
        n = 0
        for a, b in zip(full, pref):
            if a != b:
                break
            n += 1
        # If the prompt tokenization is longer than the full one (can happen
        # when the merge changes the tail), fall back to the full length.
        start = min(n, len(full) - 1)
        if start >= len(full):
            raise ValueError("the answer encoded to nothing")
        return full, start

    def stop_id(self, stop_text: str) -> int | None:
        ids = self.encode_ids(stop_text)
        if len(ids) != 1:
            return None
        return ids[0]


# --------------------------------------------------------------------------
# data plumbing
# --------------------------------------------------------------------------
def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in
            path.read_text(encoding="utf-8").splitlines() if l.strip()]


class Cycle:
    """Shuffled cycle over a list; reshuffles when exhausted."""

    def __init__(self, n: int, rng: random.Random):
        self.n = n
        self.rng = rng
        self.order: list[int] = []
        self.pos = 0

    def take(self, k: int) -> list[int]:
        out: list[int] = []
        while len(out) < k:
            if self.pos >= len(self.order):
                self.order = list(range(self.n))
                self.rng.shuffle(self.order)
                self.pos = 0
            take = min(k - len(out), len(self.order) - self.pos)
            out.extend(self.order[self.pos: self.pos + take])
            self.pos += take
        return out


def collate_task(rows: list[dict], codec: BpeCodec, block_size: int):
    """Encode a task batch -> (X, Y, keep). Only the answer span is supervised."""
    encoded = [codec.encode_row(r["prompt"], r["answer"]) for r in rows]
    seqs = [ids[:block_size] for ids, _ in encoded]
    T = max(len(s) for s in seqs)
    X = torch.zeros((len(rows), T), dtype=torch.long)
    Y = torch.full((len(rows), T), -100, dtype=torch.long)
    keep = torch.zeros((len(rows), T), dtype=torch.bool)
    for i, (ids, start) in enumerate(encoded):
        ids = ids[:block_size]
        n = len(ids)
        start = min(start, n - 1)
        X[i, :n] = torch.tensor(ids, dtype=torch.long)
        keep[i, :n] = True
        # predict token t+1 from position t -> the answer begins at position
        # `start-1`, so the first supervised target is at index start-1
        Y[i, max(0, start - 1):n - 1] = torch.tensor(ids[start:n],
                                                     dtype=torch.long)
    return X, Y, keep


def ce_sum_and_count(logits: torch.Tensor, targets: torch.Tensor,
                      keep: torch.Tensor | None = None):
    """Token-level CE sum and the number of supervised tokens."""
    if keep is not None:
        logits = logits[keep]
        targets = targets[keep]
    flat_logits = logits.reshape(-1, logits.size(-1)).float()
    flat_targets = targets.reshape(-1)
    n = int((flat_targets != -100).sum().item())
    if n == 0:
        zero = flat_logits.sum() * 0.0
        return zero, 0
    loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=-100,
                           reduction="sum")
    return loss, n


def z_term(logits: torch.Tensor, keep: torch.Tensor | None,
           z_weight: float) -> torch.Tensor:
    """The z-loss term as a SUM over positions (z_weight * Σ lse²).

    The caller divides by the step's total real-position count, so the task and
    replay terms together form one position-mean over the union. This is the
    P3-audit fix: the old code returned a mean over `keep` and was then scaled
    by (answer tokens)/(step tokens), which gave task positions ~0.55x and
    replay positions ~1.37x the intended per-position z-weight
    (P3_AUDIT.md F3; A2's exact-gradient claim was false for z)."""
    if z_weight <= 0:
        return logits.sum() * 0.0
    if keep is not None:
        logits = logits[keep]
    lse = torch.logsumexp(logits.float(), dim=-1)
    return z_weight * (lse ** 2).sum()


@torch.no_grad()
def task_exact(model: GPT, codec: BpeCodec, rows: list[dict], device: str,
               limit: int, max_new: int, stop_id: int | None,
               batch_size: int) -> float:
    """Greedy exact-match on the task validation rows."""
    model.eval()
    rows = rows[:limit]
    seqs = [codec.encode_ids(r["prompt"]) for r in rows]
    outs = generate_greedy(model, seqs, max_new=max_new, stop_id=stop_id,
                           batch_size=batch_size)
    preds = [codec.decode(o).strip() for o in outs]
    golds = [r["answer"].strip() for r in rows]
    model.train()
    return sum(p == g for p, g in zip(preds, golds)) / max(1, len(golds))


@torch.no_grad()
def english_val_loss(model: GPT, corpus: PackedCorpus, device: str,
                     batches: int, seed: int) -> float:
    """Deterministic English loss on fixed windows of val.bin (retention gate)."""
    model.eval()
    rng = np.random.default_rng(seed)
    tot, n = 0.0, 0
    for _ in range(batches):
        w = corpus.batch(1, rng).to(device)
        x, y = w[:, :-1], w[:, 1:]
        logits, _ = model(x, None)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                               y.reshape(-1), reduction="mean")
        tot += float(loss.item())
        n += 1
    model.train()
    return tot / max(1, n)


def get_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * t))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="the 44M base checkpoint")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json")
    ap.add_argument("--task", required=True, help="dir with train.jsonl/val.jsonl")
    ap.add_argument("--replay", required=True,
                    help="dir with train.bin/val.bin/meta.json (FineWeb)")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch_size", type=int, default=64,
                    help="supervised tokens per step (task + replay)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--replay_frac", type=float, default=0.75)
    ap.add_argument("--replay_frac_mode", choices=["tokens", "rows"],
                    default="tokens")
    ap.add_argument("--micro_replay_windows", type=int, default=8,
                    help="replay windows per gradient micro-batch "
                         "(memory bound; 0 = one batch). The step's DATA is "
                         "unchanged -- only the forward/backward is split.")
    ap.add_argument("--micro_task_rows", type=int, default=512,
                    help="task rows per gradient micro-batch (0 = one batch)")
    ap.add_argument("--z_loss", type=float, default=-1.0,
                    help="-1 keeps the base checkpoint's z_loss_weight")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_limit", type=int, default=200)
    ap.add_argument("--val_batches", type=int, default=20)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--save_every", type=int, default=0)
    ap.add_argument("--seed", type=int, default=777001)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop_text", type=str, default="\n")
    ap.add_argument("--max_new", type=int, default=32)
    args = ap.parse_args()

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ck["config"])
    z_weight = float(cfg_dict.get("z_loss_weight", 0.0))
    if args.z_loss >= 0:
        z_weight = args.z_loss
    cfg_dict["z_loss_weight"] = z_weight          # B6: keep the base's value
    cfg = GPTConfig(**cfg_dict)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng_np = np.random.default_rng(args.seed)
    rng = random.Random(args.seed)

    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.train()
    nparams = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={nparams:,} vocab={cfg.vocab_size} "
          f"block={cfg.block_size} z_loss={z_weight}", flush=True)

    codec = BpeCodec(args.tokenizer)
    if codec.vocab_size != cfg.vocab_size:
        raise SystemExit(f"tokenizer vocab {codec.vocab_size} != model vocab "
                         f"{cfg.vocab_size}")
    stop_id = codec.stop_id(args.stop_text)
    if stop_id is None:
        print(f"WARNING: stop text {args.stop_text!r} is not a single token; "
              "generation will be truncated by max_new", flush=True)

    task_dir = Path(args.task)
    task_train = load_jsonl(task_dir / "train.jsonl")
    task_val = load_jsonl(task_dir / "val.jsonl")
    replay_dir = Path(args.replay)
    replay = PackedCorpus(replay_dir / "train.bin", cfg.block_size)
    replay_val = PackedCorpus(replay_dir / "val.bin", cfg.block_size)
    print(f"task train {len(task_train):,}  task val {len(task_val):,}  "
          f"replay tokens {replay.n:,}", flush=True)

    # how many supervised tokens does one task row cost?
    probe = min(32, len(task_train))
    Xp, Yp, Kp = collate_task(task_train[:probe], codec, cfg.block_size)
    task_tokens_per_row = float((Yp != -100).sum().item()) / max(1, probe)
    print(f"task tokens per row (probe of {probe}): {task_tokens_per_row:.1f}",
          flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    task_cycle = Cycle(len(task_train), rng)

    n_replay_tokens = int(round(args.replay_frac * args.batch_size))
    n_task_tokens = max(1, args.batch_size - n_replay_tokens)
    rows_per_replay_batch = max(1, int(round(n_replay_tokens / cfg.block_size)))
    rows_per_task_batch = max(1, int(round(n_task_tokens / task_tokens_per_row)))
    if args.replay_frac_mode == "rows":
        rows_per_replay_batch = max(1, int(round(
            args.replay_frac * (rows_per_task_batch + rows_per_replay_batch)
            / (1 - args.replay_frac))))
    print(f"per step: task rows ~{rows_per_task_batch}, replay windows "
          f"{rows_per_replay_batch} ({rows_per_replay_batch * cfg.block_size} "
          f"tokens)", flush=True)

    metrics: list[dict] = []
    t0 = time.time()

    # ------------------------------------------------------------------
    # gradient micro-batching (memory, not dose)
    #
    # The registered step budget (batch_size supervised tokens) can exceed
    # what one forward/backward fits in GPU memory at 44M x 16k vocab. The
    # step's data is drawn EXACTLY as before (same RNG calls, same rows and
    # windows), then split into micro-batches; each micro's loss is scaled by
    # 1/N where N is the step's total supervised token count, so the summed
    # gradient equals the full-batch gradient (d(sum/N)/dθ = (1/N) d(sum)/dθ).
    # Only the floating-point reduction order changes. 0 disables the split.
    # ------------------------------------------------------------------
    def split(seq: list, size: int) -> list:
        if size <= 0 or len(seq) <= size:
            return [seq]
        return [seq[i:i + size] for i in range(0, len(seq), size)]

    for step in range(args.steps):
        lr = get_lr(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr

        # draw the step's data exactly as the single-batch path did
        task_rows = [task_train[i] for i in task_cycle.take(rows_per_task_batch)]
        w = replay.batch(rows_per_replay_batch, rng_np)
        n_r = int(w.shape[0]) * cfg.block_size

        # pass 1: collate the task chunks and count the step's tokens
        task_chunks = []
        n_t = 0
        n_pos_t = 0
        for chunk in split(task_rows, args.micro_task_rows):
            X, Y, keep = collate_task(chunk, codec, cfg.block_size)
            n = int((Y != -100).sum().item())
            task_chunks.append((X, Y, keep, n))
            n_t += n
            n_pos_t += int(keep.sum().item())
        # positions for the z-loss: task = real (prompt+answer) positions,
        # replay = every window contributes block_size-1 positions
        n_pos = max(1, n_pos_t + w.shape[0] * (cfg.block_size - 1))
        N = max(1, n_t + n_r)

        # pass 2: forward/backward per micro-batch, gradient accumulation
        opt.zero_grad(set_to_none=True)
        loss_value = 0.0
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            for X, Y, keep, n in task_chunks:
                X, Y, keep = X.to(device), Y.to(device), keep.to(device)
                logits, _ = model(X, None, pad_mask=keep)
                ce, _ = ce_sum_and_count(logits, Y, keep)
                z = z_term(logits, keep, z_weight)
                loss_micro = ce / N + z / n_pos
                scaler.scale(loss_micro).backward()
                loss_value += float(loss_micro.detach())
                del logits
            for w_chunk in split(w, args.micro_replay_windows):
                wm = w_chunk.to(device)
                rx, ry = wm[:, :-1], wm[:, 1:]
                logits, _ = model(rx, None)
                ce, n_m = ce_sum_and_count(logits, ry, None)
                z = z_term(logits, None, z_weight)
                loss_micro = ce / N + z / n_pos
                scaler.scale(loss_micro).backward()
                loss_value += float(loss_micro.detach())
                del logits

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % args.log_every == 0 or step == args.steps - 1:
            dt = time.time() - t0
            print(f"step {step:5d} loss {loss_value:.4f} lr {lr:.2e} "
                  f"task_tok {n_t} replay_tok {n_r} "
                  f"tok/s {(n_t + n_r) / max(dt, 1e-9):.0f}", flush=True)
            t0 = time.time()

        if step % args.eval_every == 0 or step == args.steps - 1:
            acc = task_exact(model, codec, task_val, device, args.eval_limit,
                             args.max_new, stop_id, 16)
            eng = english_val_loss(model, replay_val, device, args.val_batches,
                                    seed=12345)
            row = {"step": step, "train_loss": loss_value, "lr": lr,
                   "task_val_exact": round(acc, 4),
                   "english_val_loss": round(eng, 4),
                   "task_tokens": n_t, "replay_tokens": n_r}
            metrics.append(row)
            print(f"EVAL step {step:5d} task_exact {acc:.3f} english {eng:.3f}",
                  flush=True)

        if args.save_every and step > 0 and step % args.save_every == 0:
            save_checkpoint(out / f"ckpt_step{step}.pt", model, chars=None,
                            step=step, extra={"cpt": vars(args)})

    save_checkpoint(out / "ckpt.pt", model, chars=None, step=args.steps,
                    extra={"cpt": vars(args),
                           "tokenizer": {"file": str(args.tokenizer),
                                         "sha256": codec.sha256(),
                                         "vocab_size": codec.vocab_size}})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                       encoding="utf-8")
    print(f"saved {out / 'ckpt.pt'}", flush=True)


if __name__ == "__main__":
    main()
