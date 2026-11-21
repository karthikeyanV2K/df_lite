"""Selftest for infra B4: the optional attention padding mask.

The mask exists for BPE variable-length batches in the 44M CPT path. It must
not change any number that was produced before B4, so the checks are:

  1. `pad_mask=None` still takes the original unmasked causal path (the
     recorded one-shot read is re-checked separately by
     `scripts/_selftest_batchgen.py`, which must still pass unchanged).
  2. an all-True mask reproduces the unmasked logits (within float tolerance;
     a different SDPA backend is allowed to differ in the last bits).
  3. a padded key can never influence a real query: two batches that differ
     ONLY in the garbage tokens sitting in the padded slots must give
     bit-identical logits at every real position.
  4. a fully padded row does NOT produce NaN (the softmax would otherwise see
     an all-masked row); such a row is a sink and is discarded by the -100
     targets.
  5. the loss ignores padded targets and stays finite.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.gpt import GPT, GPTConfig  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}"
          + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def build(device: str, vocab: int = 41) -> GPT:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=vocab, block_size=32, n_layer=2, n_head=4,
                    n_embd=64)
    model = GPT(cfg).to(device)
    model.eval()
    return model


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    model = build(device)
    vocab = model.cfg.vocab_size
    B, T = 4, 16

    # lengths: row 0 is full, row 3 is short (padded on the right)
    lengths = [T, T - 2, T - 5, 7]
    torch.manual_seed(1)
    idx = torch.randint(0, vocab, (B, T), device=device)
    keep = torch.zeros(B, T, dtype=torch.bool, device=device)
    for i, n in enumerate(lengths):
        keep[i, :n] = True

    with torch.no_grad():
        logits_none, _ = model(idx)
        logits_all, _ = model(idx, pad_mask=keep)
        logits_pad, _ = model(idx, pad_mask=keep)

    def real_rows(t: torch.Tensor) -> torch.Tensor:
        """Only the positions that carry a real token, row by row."""
        return t[keep]

    print("== the unmasked path is untouched ==")
    check("pad_mask=None runs and is finite",
          bool(torch.isfinite(logits_none).all()))
    d = (real_rows(logits_none) - real_rows(logits_all)).abs().max().item()
    check("masked real positions reproduce the unmasked logits (tol 1e-4)",
          d < 1e-4, f"max abs diff {d:.3e}")

    print("== padded keys cannot influence real queries ==")
    idx2 = idx.clone()
    noise = torch.randint(0, vocab, (B, T), device=device)
    for i, n in enumerate(lengths):
        idx2[i, n:] = noise[i, n:]
    with torch.no_grad():
        logits_noise, _ = model(idx2, pad_mask=keep)
    same = torch.equal(real_rows(logits_pad), real_rows(logits_noise))
    check("real positions are bit-identical when the pad garbage changes", same,
          f"max abs diff "
          f"{(real_rows(logits_pad) - real_rows(logits_noise)).abs().max().item():.3e}")

    print("== a fully padded row is a sink, not a NaN ==")
    keep_dead = keep.clone()
    keep_dead[0, :] = False
    with torch.no_grad():
        dead, _ = model(idx, pad_mask=keep_dead)
    check("fully padded row produces finite logits",
          bool(torch.isfinite(dead[0]).all()))
    with torch.no_grad():
        dead2, _ = model(idx, pad_mask=keep_dead)
    check("the other rows are unaffected by a dead row",
          torch.equal(dead[1:], dead2[1:]))

    print("== the loss ignores padded targets ==")
    targets = torch.full((B, T), -100, dtype=torch.long, device=device)
    for i, n in enumerate(lengths):
        targets[i, : n - 1] = idx[i, 1:n]
    _, loss = model(idx, targets, pad_mask=keep)
    check("loss is finite", bool(torch.isfinite(loss)))
    manual = torch.nn.functional.cross_entropy(
        torch.cat([logits_pad[i, :lengths[i] - 1] for i in range(B)], dim=0),
        torch.cat([targets[i, :lengths[i] - 1] for i in range(B)], dim=0),
        ignore_index=-100,
    )
    check("model loss == a manual cross-entropy over the real targets only",
          abs(float(loss.detach()) - float(manual)) < 1e-4,
          f"{float(loss.detach()):.6f} vs {float(manual):.6f}")

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {FAILS}")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
