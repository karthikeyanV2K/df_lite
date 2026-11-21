"""Selftest: the chunked training loss equals the original full-tensor loss.

The P4 probe v1 OOM'd in the z-loss (`logits.float()` on a 268M-element
tensor). model/gpt.py now computes CE + z in position chunks when targets are
given. This pins the equivalence, including ignored (-100) targets and the
z-term's mean over ALL positions (padding included), which is what the old
code did.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))
from model.gpt import GPT, GPTConfig  # noqa: E402


def reference(m: GPT, idx: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """The pre-chunk forward's loss, computed directly from the internals."""
    B, T = idx.shape
    x = m.drop(m.tok_emb(idx))
    cos, sin = m.rope_cos[:T], m.rope_sin[:T]
    for block in m.blocks:
        x = block(x, cos, sin, None)
    x = m.norm_f(x)
    logits = m.lm_head(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           tgt.reshape(-1), ignore_index=-100)
    lse = torch.logsumexp(logits.float(), dim=-1)
    return loss + m.cfg.z_loss_weight * (lse ** 2).mean()


def main() -> None:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=97, block_size=16, n_layer=2, n_head=2,
                    n_embd=32, dropout=0.0, z_loss_weight=1e-4)
    m = GPT(cfg)
    m.eval()

    idx = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    tgt = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    tgt[:, :3] = -100            # ignored targets, as in a masked task batch

    with torch.no_grad():
        ref = reference(m, idx, tgt)
        logits, new = m(idx, tgt)

    diff = abs(float(ref) - float(new))
    print(f"reference {float(ref):.8f}  chunked {float(new):.8f}  diff {diff:.2e}")
    assert logits is None, "the training path must not return full logits"
    assert diff < 1e-4, f"chunked loss differs from the reference by {diff}"

    # z-loss off must also match
    cfg2 = GPTConfig(**{**cfg.__dict__, "z_loss_weight": 0.0})
    m2 = GPT(cfg2)
    m2.load_state_dict(m.state_dict())
    m2.eval()
    with torch.no_grad():
        ref2 = reference(m2, idx, tgt)
        _, new2 = m2(idx, tgt)
    diff2 = abs(float(ref2) - float(new2))
    print(f"z=0 reference {float(ref2):.8f}  chunked {float(new2):.8f}  diff {diff2:.2e}")
    assert diff2 < 1e-4, diff2

    # more positions than one chunk (200x16 = 3,200 > 2,048) must accumulate
    idx3 = torch.randint(0, cfg.vocab_size, (200, cfg.block_size))
    tgt3 = torch.randint(0, cfg.vocab_size, (200, cfg.block_size))
    with torch.no_grad():
        ref3 = reference(m, idx3, tgt3)
        _, new3 = m(idx3, tgt3)
    print(f"big reference {float(ref3):.8f}  chunked {float(new3):.8f}  "
          f"diff {abs(float(ref3) - float(new3)):.2e}")
    assert abs(float(ref3) - float(new3)) < 1e-4

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
