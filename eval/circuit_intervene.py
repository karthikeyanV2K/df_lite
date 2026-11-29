"""Ablatable KV-cached sampler: intervene on the induction circuit AT DECODE TIME.

WHY THIS FILE EXISTS
====================
P6 (closed) established, indirectly, that "the loop and the copy are the same
circuit at this scale": a training-side penalty that drove the model's
probability of the copied token from 0.836 down to 0.0138 broke the
generation-time loop, and the same penalty destroyed the P5 induction
circuit (second-copy accuracy 0.674 -> 0.040, and the causal top-3 head
ablation that removed 69.5% of the circuit's gain in the control removed
NOTHING in the treated arm).

That is two inferences stacked. A skeptic can still say: the penalty broke
the loop because it degraded the model's distribution in general, and the
circuit died as a side effect; or the loop would have broken even if the
circuit had survived.

This module makes the test DIRECT and it makes it cheap: remove the
induction circuit from a model that has never been trained, at decode time
only, and see whether the loop breaks. No training. No weights changed. The
whole experiment costs CPU minutes.

P6's registered verdict named exactly this route:
    "The training-side route would need a different mechanism - exposure to
     the model's own generations, or a decode-time intervention on the
     circuit itself - and this experiment says not to try more lambda/k
     values."

THE ABLATION
============
Identical to P5's (eval/p5_induction.py `forward_capture`): the attention
row of the ablated head is set to ZERO, so the head contributes nothing to
the residual stream. It is not a scaling, not a bias, not a logit edit.

    A = softmax(q k^T / sqrt(d))
    A[:, head] = 0.0        # <- the ablation
    y = A v

TWO MODES
=========
  unconditional : the ablation is active at every generation step.
                  This is the pure MECHANISM test. Does removing the
                  induction circuit break the loop?

  conditional   : the ablation is active only at steps where the model is
                  demonstrably repeating itself - the last K generated
                  tokens exactly match an earlier K-token span of the
                  generated text. This is the SURGICAL version, and the
                  candidate for a free, deterministic fix that costs
                  nothing outside a loop.

THE NUMERICAL PATH IS HELD CONSTANT
====================================
SDPA cannot zero a single head's attention row, so the ablated arms must
use an EXPLICIT attention path (softmax(QK^T)V). That path is not bit-identical
to SDPA. If the control used SDPA and the treatment used the explicit path,
then a difference between them would be confounded with the ablation.

So `explicit` is a SEPARATE switch from `ablate`, and **every arm - control,
treatment and placebo - uses the explicit path**. The only difference between
two arms is then the set of heads whose attention row is zeroed.

The size of the explicit-vs-SDPA difference is measured and reported
separately (selftest T3), not asserted away.

THE MODEL FILE IS NOT MODIFIED
==============================
`model/gpt.py` is sha-pinned (36ae7f4f...) and stays byte-identical. This
module re-implements the cached forward with an explicit attention path, and
`scripts/p7_selftest.py` proves that the no-ablation path agrees with
`GPT.forward` to 1e-4 and that the greedy token ids are identical to the
unmodified `eval/fast_sample.py` sampler.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from fast_sample import CachedSampler, apply_rope  # noqa: E402

__all__ = [
    "AblatableSampler", "generate_intervened", "trigger_fires",
    "head_set", "make_placebo", "TRIGGER_K",
]

# The "use the sampler's own default" sentinel.
#
# IT EXISTS BECAUSE OF A REAL BUG. `prefill(idx, ablate=None)` used to mean
# "no ablation", while the implementation read it as "fall back to
# self.ablate". The selftest built its sampler WITHOUT the ablation set, so
# the two meanings agreed there; the RUNNER built its sampler WITH the
# ablation set, so `None` meant "fall back to the treatment set" there - and
# the conditional arms, whose whole point is to ablate ONLY when the trigger
# fires, were in fact ablated at EVERY step. The selftest passed and the
# experiment would have been wrong.
#
# With this sentinel the three cases are unambiguous:
#     omit the argument -> use the sampler's default
#     pass None         -> explicitly NO ablation
#     pass a dict       -> ablate exactly those heads
_DEFAULT = object()

# The trigger's order. k = 8 is the SAME order as P5's copy mask and P6's
# penalty mask, so the whole project speaks about the same k.
TRIGGER_K = 8


def trigger_fires(hist: list[int], k: int = TRIGGER_K) -> bool:
    """True iff the last k generated tokens exactly match an earlier span.

    Only the GENERATED tokens are examined (not the prompt): the failure
    this project is about lives in the model's own output.

    k = 8 is chosen so that the repeated span is at most 8 TOKENS long,
    which is below the 8-WORD threshold of the copy8 metric. A trigger
    that fires later would leave a repeated word 8-gram already in the
    output and would put a floor under copy8 that has nothing to do with
    whether the intervention worked.
    """
    n = len(hist)
    if n < k:
        return False
    tail = tuple(hist[n - k:])
    for i in range(n - k):
        if tuple(hist[i:i + k]) == tail:
            return True
    return False


def head_set(pairs) -> dict[int, list[int]]:
    """[(layer, head), ...] -> {layer: [head, ...]} (the ablation dict)."""
    out: dict[int, list[int]] = {}
    for layer, head in pairs:
        out.setdefault(int(layer), []).append(int(head))
    return out


def make_placebo(n_layer: int, n_head: int,
                  taken: list[tuple[int, int]] | set[tuple[int, int]],
                  size: int, base_seed: int) -> list[tuple[int, int]]:
    """A placebo head set of a given size, drawn with P5's EXACT rule.

    P5 (eval/p5_induction.py) drew its placebo as:

        rng = np.random.default_rng(seed + 1)
        while len(placebo) < topk:
            li, hi = rng.integers(0, n_layer), rng.integers(0, n_head)
            if (li, hi) not in taken and hi not in placebo.get(li, []):
                placebo[li].append(hi)

    i.e. the head may not be in the treatment set, and no two placebo heads
    may share a layer. P7 reuses that rule verbatim so that P7's size-3
    placebo IS P5's registered placebo and the two experiments share one
    control instead of two look-alikes.

    `base_seed` is the seed of the generator ITSELF (P5 used `seed + 1`,
    i.e. 50506, for its top-3 placebo).
    """
    import numpy as np

    rng = np.random.default_rng(base_seed)
    taken = set(taken)
    chosen: list[tuple[int, int]] = []
    per_layer: dict[int, list[int]] = {}
    guard = 0
    while len(chosen) < size:
        guard += 1
        if guard > 10000:
            raise RuntimeError("placebo draw did not converge")
        li = int(rng.integers(0, n_layer))
        hi = int(rng.integers(0, n_head))
        if (li, hi) in taken or hi in per_layer.get(li, []):
            continue
        per_layer.setdefault(li, []).append(hi)
        chosen.append((li, hi))
    return chosen


class AblatableSampler(CachedSampler):
    """CachedSampler with an optional per-step head ablation.

    `explicit=True` switches the attention to softmax(QK^T)V so that a single
    head's attention row can be zeroed. `explicit=False` keeps the model's
    own SDPA path. The two are separate switches because the CONTROL must use
    the same path as the TREATMENT.

    The explicit path is numerically equivalent to the model's own forward up
    to floating-point summation order; the selftest measures that difference
    instead of assuming it.
    """

    def __init__(self, model, ablate: dict[int, list[int]] | None = None,
                 explicit: bool = False):
        super().__init__(model)
        self.ablate = ablate or None
        self.explicit = bool(explicit)
        self.scale = 1.0 / math.sqrt(model.cfg.n_embd // model.cfg.n_head)

    def _attn(self, li: int, q, k, v, ablate, is_causal: bool,
              explicit: bool) -> torch.Tensor:
        """Explicit attention for one layer, with the optional ablation.

        `is_causal` is True for the prefill (the query and the key are the
        same positions) and False for a decode step (the key is the whole
        cache, which is already in order). Getting this wrong is not a
        rounding error: it lets a query attend to the FUTURE, which the
        selftest catches as a 5-nat logit difference.
        """
        B, H, T, D = q.shape
        S = k.size(2)
        if not explicit:
            A = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=is_causal)
            return A.transpose(1, 2).contiguous().view(B, T, -1)
        causal = torch.ones(T, S, dtype=torch.bool, device=q.device).tril(
            diagonal=S - T)
        scores = (q @ k.transpose(-1, -2)) * self.scale
        scores = scores.masked_fill(~causal, float("-inf"))
        A = torch.softmax(scores.float(), dim=-1)
        heads = (ablate or {}).get(li)
        if heads:
            for hd in heads:
                A[:, hd] = 0.0
        y = (A.to(v.dtype) @ v)
        return y.transpose(1, 2).contiguous().view(B, T, -1)

    @torch.no_grad()
    def prefill(self, idx: torch.Tensor,
                ablate: dict[int, list[int]] | None = _DEFAULT,
                explicit: bool | None = None) -> torch.Tensor:
        self.kv = []
        self.pos = 0
        x = self.model.tok_emb(idx)
        T = idx.size(1)
        abl = self.ablate if ablate is _DEFAULT else ablate
        exp = self.explicit if explicit is None else bool(explicit)
        for i, block in enumerate(self.model.blocks):
            q, k, v = self._qkv(block, x)
            cos = self.model.rope_cos[:T]
            sin = self.model.rope_sin[:T]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            self.kv.append((k, v))
            y = self._attn(i, q, k, v, abl, is_causal=True, explicit=exp)
            x = x + block.attn.proj(y)
            x = x + block.mlp(block.norm2(x))
        self.pos = T
        x = self.model.norm_f(x)
        return self.model.lm_head(x[:, -1:, :])

    @torch.no_grad()
    def step(self, token: torch.Tensor,
             ablate: dict[int, list[int]] | None = _DEFAULT,
             explicit: bool | None = None) -> torch.Tensor:
        x = self.model.tok_emb(token)
        T = token.size(1)
        abl = self.ablate if ablate is _DEFAULT else ablate
        exp = self.explicit if explicit is None else bool(explicit)
        for i, block in enumerate(self.model.blocks):
            q, k, v = self._qkv(block, x)
            cos = self.model.rope_cos[self.pos:self.pos + T]
            sin = self.model.rope_sin[self.pos:self.pos + T]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            pk, pv = self.kv[i]
            self.kv[i] = (torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2))
            kk, vv = self.kv[i]
            y = self._attn(i, q, kk, vv, abl, is_causal=False, explicit=exp)
            x = x + block.attn.proj(y)
            x = x + block.mlp(block.norm2(x))
        self.pos += T
        x = self.model.norm_f(x)
        return self.model.lm_head(x[:, -1:, :])


@torch.no_grad()
def generate_intervened(model, codec, prompt: str, max_new: int,
                         ablate: dict[int, list[int]] | None = None,
                         trigger_k: int = 0,
                         sampler: AblatableSampler | None = None,
                         explicit: bool = True,
                         ) -> tuple[str, dict]:
    """Greedy generation with an optional circuit intervention.

    `trigger_k = 0` means UNCONDITIONAL (the ablation is active at every
    step, including the prefill). `trigger_k > 0` means CONDITIONAL: the
    ablation is active only at the steps where the generated text is
    repeating itself.

    `explicit` selects the attention path and is applied to EVERY arm, so
    that the control and the treatment differ only by the ablation.

    Returns (text, diagnostics) with:
      trigger_steps  the steps at which the repetition trigger fired
                     (computed for every arm, including the control, so the
                     control can show WHERE the failure lives)
      ablated_steps  the steps at which heads were actually zeroed
                     (equal to trigger_steps in a conditional treatment arm,
                      empty in the control and in an unconditional arm)
      n_active_steps len(ablated_steps)
    """
    ids = codec.encode_ids(prompt)
    device = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=device)
    sampler = sampler or AblatableSampler(model, ablate=None, explicit=explicit)

    unconditional = trigger_k <= 0
    # The ablation is passed EXPLICITLY at every call - never omitted, never
    # left to the sampler's default. `None` means "no ablation" and `{}`
    # means "no ablation" as well, but the explicit form leaves no room for
    # the two to be confused. (See the _DEFAULT sentinel's note: they were.)
    abl_arg = ablate if ablate else None
    # For the unconditional mode the prefill is ablated too: the head's
    # output enters the residual stream and therefore changes every
    # downstream layer's keys and values, so ablating only the decode
    # steps would leave a half-intervened model.
    logits = sampler.prefill(x, ablate=(abl_arg if unconditional else None),
                              explicit=explicit)

    out_ids: list[int] = []
    trigger_steps: list[int] = []
    ablated_steps: list[int] = []
    for t in range(max_new):
        nxt = logits.argmax(dim=-1)
        tid = int(nxt.item())
        out_ids.append(tid)
        fired = (not unconditional) and trigger_fires(out_ids, trigger_k)
        use = bool(abl_arg) and (unconditional or fired)
        if fired:
            trigger_steps.append(t)
        if use:
            ablated_steps.append(t)
        logits = sampler.step(nxt, ablate=(abl_arg if use else None),
                               explicit=explicit)

    return codec.decode(out_ids), {
        "n_active_steps": len(ablated_steps),
        "active_steps": ablated_steps,
        "trigger_steps": trigger_steps,
        "n_trigger_steps": len(trigger_steps),
        "n_generated": len(out_ids),
        "out_ids": out_ids,
    }
