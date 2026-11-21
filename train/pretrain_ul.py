"""P6: fine-tune with a repeated-context UNLIKELIHOOD penalty.

Why this script exists
----------------------
The training-side repetition work the project already did (memorised corpus
text) is a different failure from the one the models actually show at
generation time: under greedy decoding, 30% of the craft model's completions
collapse into one repeated sentence, and 70% of its generated 4-grams are
copies of its own earlier text (P5's induction circuit firing on the model's
own output).

P6 asks a falsifiable question: can a TRAINING-SIDE penalty break that loop
without destroying the copy capability that P5 measured? The tension is real:
the mechanism that keeps a loop alive is the same mechanism that lets the
model copy, so a penalty strong enough to break the loop may erase induction.

The penalty
-----------
For a target position t (predicting x_t from x_{<t}) in a 1,024-token window,
let the k-gram ending at x_t be x_{t-k+1..t}. If that k-gram already occurred
earlier in the same window, the position is a COPY POSITION: the text is
literally repeating itself, and CE is telling the model to put high
probability on the repeated continuation.

At those positions the loss becomes

    L = CE + lambda * mean_copy_positions [ -log(1 - p(x_t | x_{<t})) ]

which is the Welleck-style unlikelihood term restricted to duplicate
CONTEXTS rather than to duplicate tokens (the latter would punish every
second "the" and wreck the language model). -log(1-p) is the convex repulsion
from p=1; its equilibrium against CE is p* = 1/(1+lambda), and it dominates
the CE pull once p > 1/(1+lambda).

Why k matters (measured, not guessed - scripts/repeat_prevalence.py):
    k=8   1.58% of natural training positions are copy positions, but 95.3%
          of the positions inside a degenerate loop are
    k=16  0.37% of natural positions, 94.5% inside a loop
So the penalty can be aimed almost entirely at the failure mode.

This script does NOT modify model/gpt.py. It re-implements the forward from
the same submodules (the same discipline as eval/fast_sample.py) and proves
equality with GPT.forward in `--selftest`: the CE term must match the
model's own chunked loss to <= 1e-4 on a toy model, and the copy-position
mask must be validated against a hand-worked example.

Usage (Kaggle, 2x T4):
    torchrun --standalone --nproc_per_node=2 train/pretrain_ul.py \
        --data /kaggle/input/<dataset> \
        --ckpt /kaggle/input/<ckpt_dataset>/lm126m_craft/ckpt.pt \
        --out runs/p6_a1 --ft_steps 1500 --ft_lr 6e-5 --ft_warmup 50 \
        --ul_lambda 0.25 --ul_k 8 --batch_size 8 --accum 2 --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from model.gpt import GPT, GPTConfig  # noqa: E402
from pretrain import PackedCorpus, get_lr, setup_dist  # noqa: E402


# --------------------------------------------------------------------------
# copy-position detection (numpy; runs on the CPU, off the GPU stream)
# --------------------------------------------------------------------------
def copy_mask(row: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask over END positions i (INCLUSIVE).

    mask[i] = True iff the k-gram row[i-k+1 : i+1] occurred earlier in `row`.

    In other words: position i is a copy position when the model, on being
    asked to predict row[i], would be completing a k-gram it has already
    produced. That is exactly the event CE rewards and the unlikelihood term
    must punish, and it is the same k-gram rule that HF's no_repeat_ngram
    decoding bans (the continuation of a repeated context).

    Canonical implementation for the whole project: scripts/repeat_prevalence.py
    and scripts/copy_pressure.py import THIS function, so the prevalence
    measured for the design and the mask used in training can never drift.
    """
    n = row.shape[0]
    mask = np.zeros(n, dtype=bool)
    if n < k:
        return mask
    seen: set[tuple[int, ...]] = set()
    for i in range(k - 1, n):
        gram = tuple(int(t) for t in row[i - k + 1:i + 1])
        if gram in seen:
            mask[i] = True
        else:
            seen.add(gram)
    return mask


def copy_mask_batch(x: torch.Tensor, k: int) -> torch.Tensor:
    """(B, T+1) full windows -> (B, T) mask aligned with the model's TARGETS.

    The model predicts target[j] = row[j+1], so the k-gram that ends at the
    target is the one ending at index j+1. This function returns
    mask_target[j] = copy_mask(row)[j+1].
    """
    arr = x.detach().cpu().numpy().astype(np.int64)
    out = np.zeros((arr.shape[0], max(0, arr.shape[1] - 1)), dtype=bool)
    for b in range(arr.shape[0]):
        out[b] = copy_mask(arr[b], k)[1:]
    return torch.from_numpy(out)


# --------------------------------------------------------------------------
# forward with hidden states (the model's own maths, re-implemented)
# --------------------------------------------------------------------------
def forward_hidden(model: GPT, idx: torch.Tensor) -> torch.Tensor:
    """Final hidden states, exactly as GPT.forward computes them."""
    T = idx.size(1)
    x = model.drop(model.tok_emb(idx))
    cos = model.rope_cos[:T]
    sin = model.rope_sin[:T]
    for block in model.blocks:
        x = block(x, cos, sin, None)
    return model.norm_f(x)


def ce_and_ult(model: GPT, hidden: torch.Tensor, targets: torch.Tensor,
               ul_mask: torch.Tensor | None, chunk: int = 2048,
               p_clamp: float = 1e-3):
    """Chunked CE (identical to GPT.forward's) plus the unlikelihood term.

    The full (B, T, vocab) logits are never materialised: at 16x1024x16384
    that tensor is 537 MB in fp16 and the fp32 copies do not fit beside the
    activations on a 15 GB T4 (the P4 probe OOMed at exactly that line).

    Every accumulator stays a TENSOR so the graph survives: accumulating
    `float(...)` instead silently detaches the loss and the backward pass
    fails with "'float' object has no attribute 'backward'" (caught by the
    CPU smoke test, not by the loss-value check).
    """
    flat_x = hidden.reshape(-1, hidden.size(-1))
    tgt = targets.reshape(-1)
    mask_flat = ul_mask.reshape(-1) if ul_mask is not None else None
    n = flat_x.size(0)
    zero = flat_x.new_zeros((), dtype=torch.float32)
    ce_sum = zero
    z_sum = zero
    ult_sum = zero
    n_valid = 0
    ult_n = 0
    for i in range(0, n, chunk):
        lg = model.lm_head(flat_x[i:i + chunk]).float()
        t = tgt[i:i + chunk]
        ce_sum = ce_sum + F.cross_entropy(lg, t, ignore_index=-100,
                                          reduction="sum")
        n_valid += int((t != -100).sum())
        if model.cfg.z_loss_weight > 0:
            z_sum = z_sum + (torch.logsumexp(lg, dim=-1) ** 2).sum()
        if mask_flat is not None:
            m = mask_flat[i:i + chunk]
            if bool(m.any()):
                logp = torch.log_softmax(lg, dim=-1)
                tgt_logp = logp.gather(1, t.clamp_min(0).unsqueeze(1)).squeeze(1)
                p = tgt_logp.exp().clamp(min=1e-6, max=1.0 - p_clamp)
                # -log(1 - p): the convex repulsion from a certain copy
                ult = -torch.log1p(-p)
                ult_sum = ult_sum + ult[m].sum()
                ult_n += int(m.sum())
    loss = ce_sum / max(1, n_valid)
    if model.cfg.z_loss_weight > 0:
        loss = loss + model.cfg.z_loss_weight * (z_sum / max(1, n))
    ult_mean = ult_sum / max(1, ult_n)
    return loss, ult_mean, ult_n, n_valid


def ft_lr(step: int, total: int, base: float, warmup: int) -> float:
    """Cosine to a 0.1x floor over the FINE-TUNE's own horizon."""
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


# --------------------------------------------------------------------------
# selftest: our re-implementation == the model's own forward
# --------------------------------------------------------------------------
def selftest() -> None:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=2,
                    n_embd=32, dropout=0.0, z_loss_weight=1e-4)
    model = GPT(cfg)
    model.eval()
    x = torch.randint(0, 64, (3, 32))
    y = torch.randint(0, 64, (3, 32))

    # 1. CE from our chunked path == GPT.forward's own loss (CE + z-loss)
    with torch.no_grad():
        _, ref = model(x, y)
        hidden = forward_hidden(model, x)
        ours, ult_mean, ult_n, _ = ce_and_ult(model, hidden, y, None)
    d = abs(float(ours) - float(ref))
    print(f"loss agreement: ours {float(ours):.8f} vs GPT.forward {float(ref):.8f} "
          f"|diff| {d:.2e}")
    assert d < 1e-4, "re-implemented loss does not match GPT.forward"

    # 2. hidden states == logits from GPT.forward (targets=None)
    with torch.no_grad():
        logits_ref, _ = model(x)
        logits_ours = model.lm_head(hidden)
    d2 = float((logits_ref - logits_ours).abs().max())
    print(f"logit agreement: max abs diff {d2:.2e}")
    assert d2 < 1e-4, "re-implemented forward does not match GPT.forward"

    # 3. copy mask against a hand-worked example.
    #    Row: 1 2 3 4 9 1 2 3 4 5
    #    The 4-gram (1,2,3,4) occurs at 0..3 and again at 5..8, so the position
    #    ENDING the second occurrence (i=8) is a copy position.
    row = np.array([1, 2, 3, 4, 9, 1, 2, 3, 4, 5], dtype=np.int64)
    k = 4
    m4 = copy_mask(row, k)
    expected = np.zeros(len(row), dtype=bool)
    for i in range(k - 1, len(row)):
        gram = tuple(row[i - k + 1:i + 1].tolist())
        if any(tuple(row[s:s + k].tolist()) == gram for s in range(0, i - k + 1)):
            expected[i] = True
    assert np.array_equal(m4, expected), f"copy mask wrong: {m4} vs {expected}"
    assert m4[8] and not m4[:8].any(), f"unexpected mask {m4}"
    print(f"copy mask hand-check: {m4.astype(int).tolist()} OK")

    # 3b. overlapping repeats count too (six 1s: the 4-gram (1,1,1,1) occurs
    #     at 0..3 and at 1..4, so i=4 and i=5 are copy positions)
    m_ov = copy_mask(np.array([1, 1, 1, 1, 1, 1], dtype=np.int64), 4)
    assert m_ov.tolist() == [False, False, False, False, True, True], m_ov
    print("copy mask overlapping case OK")

    # 3c. the target alignment: target j is predicted from row[j], and the
    #     k-gram that ends at the TARGET is the one ending at index j+1.
    full = torch.tensor([row.tolist()], dtype=torch.long)
    mt = copy_mask_batch(full, k)
    assert mt.shape == (1, len(row) - 1)
    assert bool(mt[0, 7]) and not bool(mt[0, 6]), mt
    print("copy mask target alignment OK")

    # 4. the ULT term is monotone in p and -> inf as p -> 1
    vals = [-math.log1p(-p) for p in (0.0, 0.1, 0.5, 0.9, 0.99)]
    assert all(b > a for a, b in zip(vals, vals[1:])), vals
    assert vals[-1] > 4.0
    print(f"ult algebra OK: {[round(v, 3) for v in vals]}")
    print("SELFTEST PASS")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir containing train.bin, val.bin")
    ap.add_argument("--ckpt", required=True, help="checkpoint to fine-tune FROM")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ft_steps", type=int, default=1500)
    ap.add_argument("--ft_lr", type=float, default=6e-5)
    ap.add_argument("--ft_warmup", type=int, default=50)
    ap.add_argument("--ul_lambda", type=float, default=0.0,
                    help="weight of the unlikelihood term; 0 = control arm")
    ap.add_argument("--ul_k", type=int, default=8,
                    help="k-gram order of the repeated-context detection")
    ap.add_argument("--ul_start_frac", type=float, default=0.0,
                    help="fraction of fine-tune steps before the penalty turns on")
    ap.add_argument("--batch_size", type=int, default=8, help="per GPU micro-batch")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--val_batch_size", type=int, default=8,
                    help="windows per val batch (the P4/P5 harmonized estimator "
                         "uses 1; the training-time val is only a progress log)")
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=424243)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dist_url", type=str, default="")
    ap.add_argument("--tokenizer", type=str, default="")
    ap.add_argument("--reset_optimizer", action="store_true",
                    help="drop the pretrained AdamW moments and start fresh")
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    rank, world, device = setup_dist(cuda_ok=(args.device != "cpu"),
                                     dist_url=args.dist_url)
    is_main = rank == 0
    amp_dtype = torch.float16 if device.startswith("cuda") else torch.float32

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)

    torch.manual_seed(args.seed + rank)
    rng = np.random.default_rng(args.seed + rank)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.grad_checkpoint = False
    nparams = sum(p.numel() for p in model.parameters())
    base_step = int(ck.get("step", 0))
    if is_main:
        print(f"rank={rank} world={world} device={device} params={nparams:,} "
              f"base_step={base_step} ft_steps={args.ft_steps} "
              f"ul_lambda={args.ul_lambda} ul_k={args.ul_k}", flush=True)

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
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.ft_lr, betas=(0.9, 0.95), eps=1e-8,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    if not args.reset_optimizer and isinstance(ck.get("opt"), dict):
        try:
            opt.load_state_dict(ck["opt"])
            if is_main:
                print("optimizer state carried over from the pretrained run",
                      flush=True)
        except (ValueError, KeyError) as e:
            if is_main:
                print(f"optimizer state not reusable ({e}); starting fresh",
                      flush=True)
    if isinstance(ck.get("scaler"), dict) and device.startswith("cuda"):
        try:
            scaler.load_state_dict(ck["scaler"])
        except (ValueError, KeyError):
            pass
    del ck

    def find(name: str) -> Path:
        exact = data / name
        if exact.exists():
            return exact
        hits = sorted(data.rglob(name))
        if hits:
            return hits[0]
        raise SystemExit(f"could not find {name} under {data}")

    train_corpus = PackedCorpus(find("train.bin"), cfg.block_size)
    val_corpus = PackedCorpus(find("val.bin"), cfg.block_size)
    if is_main:
        print(f"train={train_corpus.n:,} tokens val={val_corpus.n:,}", flush=True)

    tok_meta = None
    if args.tokenizer:
        h = hashlib.sha256()
        with open(args.tokenizer, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        tok_meta = {"file": args.tokenizer, "sha256": h.hexdigest(),
                    "vocab_size": cfg.vocab_size}

    autocast = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)
                if device.startswith("cuda") else __import__("contextlib").nullcontext())

    @torch.no_grad()
    def val_loss() -> float:
        """Progress-log validation loss (CE + z-loss, batch of windows).

        It uses a SEPARATE, re-seeded RNG, never the training stream: drawing
        validation windows from the training rng made the training data
        stream depend on how many evaluations had happened, which would have
        broken the registered guarantee that every arm sees the SAME windows
        in the SAME order whenever an arm was truncated early.

        It is also a different estimator from the registered harmonized one
        (CE only, batch size 1, 20 fixed windows, seed 12345), so this number
        is a progress log only and is never used for a decision.
        """
        model.eval()
        val_rng = np.random.default_rng(args.seed + 1000 + rank)
        tot, n = 0.0, 0
        for _ in range(args.eval_batches):
            batch = val_corpus.batch(args.val_batch_size, val_rng).to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            with autocast():
                _, loss = model(x, y)
            tot += float(loss.item())
            n += 1
        model.train()
        return tot / max(1, n)

    metrics: list[dict] = []
    ckpt_path = out / "ckpt.pt"
    rng_path = out / f"rng_rank{rank}.pt"

    def save(step_now: int, extra: dict | None = None) -> None:
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"model": raw_model.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "config": asdict(cfg),
                    "step": step_now, "metrics": metrics,
                    "base_step": base_step, "ft_args": vars(args),
                    **({"tokenizer": tok_meta} if tok_meta else {}),
                    **(extra or {})}, tmp)
        os.replace(tmp, ckpt_path)

    stop_marker = out / "STOP_AT"
    STOP_MARGIN = 50
    if is_main:
        try:
            stop_marker.unlink()
        except FileNotFoundError:
            pass

    t0 = time.time()
    last_log_t = t0
    model.train()
    step = 0
    if is_main:
        print(f"initial val_loss {val_loss():.4f}", flush=True)

    ul_on_at = int(args.ul_start_frac * args.ft_steps)
    while step < args.ft_steps:
        if args.max_minutes:
            if is_main and not stop_marker.exists() \
                    and (time.time() - t0) / 60.0 > args.max_minutes:
                stop_at = step + STOP_MARGIN
                tmp = stop_marker.with_suffix(".tmp")
                tmp.write_text(str(stop_at), encoding="utf-8")
                os.replace(tmp, stop_marker)
            if stop_marker.exists():
                if step >= int(stop_marker.read_text(encoding="utf-8").strip()):
                    break

        lr = ft_lr(step, args.ft_steps, args.ft_lr, args.ft_warmup)
        for g in opt.param_groups:
            g["lr"] = lr

        use_ul = args.ul_lambda > 0 and step >= ul_on_at
        opt.zero_grad(set_to_none=True)
        loss_value = 0.0
        ult_value = 0.0
        cop_positions = 0
        for micro in range(args.accum):
            batch = train_corpus.batch(args.batch_size, rng).to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            # The mask must be built from the FULL window (block_size+1
            # tokens): the k-gram that ends at a TARGET lives partly in the
            # token that the model has not been given as input. Passing
            # batch[:, :-1] here silently produced a mask one position short
            # and crashed the ULT gather (caught by the CPU smoke test).
            #
            # The mask is built for EVERY arm, including the control: it has
            # no effect on the loss when lambda=0, but building it everywhere
            # makes the arms' code paths literally identical and lets the
            # copy-position rate be observed in the control's log too (gate
            # G0). Only the expensive unlikelihood branch is skipped when the
            # penalty is off.
            mask = copy_mask_batch(batch, args.ul_k).to(device)
            cop_positions += int(mask.sum())
            sync_ctx = (model.no_sync()
                        if (world > 1 and micro < args.accum - 1)
                        else __import__("contextlib").nullcontext())
            with sync_ctx:
                with autocast():
                    hidden = forward_hidden(raw_model if world == 1 else model.module,
                                            x)
                    ce, ult, ult_n, _ = ce_and_ult(
                        raw_model if world == 1 else model.module, hidden, y,
                        mask if use_ul else None)
                    loss = ce + (args.ul_lambda * ult if use_ul else 0.0)
                scaler.scale(loss / args.accum).backward()
            loss_value += float(ce.detach()) / args.accum
            ult_value += float(ult.detach()) / args.accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1

        if is_main and step % args.log_every == 0:
            now = time.time()
            dt = max(now - last_log_t, 1e-9)
            last_log_t = now
            tok_s = (args.batch_size * cfg.block_size * world * args.accum
                     * args.log_every / dt)
            # copypos is logged for EVERY arm (the mask is built for every
            # arm); `ult` only appears when the penalty term is active.
            extra = (f" ult {ult_value:.4f}" if use_ul else "") + \
                    f" copypos {cop_positions}"
            print(f"step {step:6d}/{args.ft_steps} ce {loss_value:.4f} "
                  f"lr {lr:.2e} tok/s {tok_s:,.0f}{extra}", flush=True)

        if step % args.eval_every == 0 or step == args.ft_steps:
            vl = val_loss()
            if is_main:
                metrics.append({"step": step, "val_loss": vl, "lr": lr,
                                "ce": loss_value, "ult": ult_value})
                print(f"EVAL step {step:5d} val_loss {vl:.4f}", flush=True)

        if step % args.save_every == 0:
            if is_main:
                save(step)
            torch.save({"torch": torch.get_rng_state(),
                        "numpy": rng.bit_generator.state}, rng_path)

    vl = val_loss()
    torch.save({"torch": torch.get_rng_state(),
                "numpy": rng.bit_generator.state}, rng_path)
    if is_main:
        save(step, {"final_val_loss": vl})
        (out / "metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in metrics) + "\n", encoding="utf-8")
        (out / "result.json").write_text(json.dumps({
            "steps": step, "base_step": base_step, "val_loss": vl,
            "params": nparams, "ul_lambda": args.ul_lambda, "ul_k": args.ul_k,
            "ft_lr": args.ft_lr, "ft_steps": args.ft_steps,
            "tokens_seen": step * args.batch_size * args.accum * cfg.block_size * world,
        }, indent=2), encoding="utf-8")
        print(f"DONE val_loss {vl:.4f} steps {step}", flush=True)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
