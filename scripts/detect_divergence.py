"""Divergence guard for training runs.

WHAT THIS IS FOR
================
On 2026-11-29 the three deltakeep pretrain arms each ran to completion
(kernel status COMPLETE), each staged a 1.14 GB checkpoint, and each FAILED to
upload it. The reason the checkpoints were worthless is that the training
**diverged**: the loss started at ~10.30 nats (random-init for a 32,768-token
vocabulary is ln(32768) = 10.398), descended to 6.12 by step 130, and then
rose monotonically to 41.0 nats, finishing at 25.8. A model whose loss is
25 nats is far worse than uniform. `COMPLETE` means the kernel ran the step
schedule; it does not mean the training worked.

This module is the gate that turns that into a failure instead of a silent
4-GPU-hour waste. It is deliberately tiny, dependency-free and usable both
as a streaming guard inside a training loop and as a batch analyser over a
log file.

THE CRITERION
==============
A run is declared diverged when EITHER of these holds, for CONSECUTIVE
consecutive logged windows, at or after MIN_STEP:

  A. **the loss has walked away from the run's own best value** by more than
     MIN_EXCURSION nats. This is the clause that fires early on the real
     failure, and it is the one that needs the noise guard.
  B. **the loss is worse than uniform** by more than 1 nat, i.e.
     loss > ln(vocab_size) + 1.0. A healthy run never approaches this, so the
     clause cannot fire on a healthy run; it is here so that a run that is bad
     *from the start* (a broken corpus, a bad init) is caught too, rather
     than waiting for a minimum that never comes.

The two clauses are INDEPENDENT, not combined into one threshold. That
distinction matters and the first version of this file got it wrong: folding
them into `max(best + excursion, ln(V) + 1.0)` means the `ln(V)` floor
silently masks the excursion clause whenever the vocabulary is large (for a
16,384-token vocabulary the floor is 10.70 nats, so a healthy run sitting at
4.0 nats can never trip the excursion clause at all). Kept separate, clause A
fires on the real failure at roughly step 400 instead of step 660, and clause
B still catches the bad-from-the-start case - which a single combined
threshold can never catch, because the running minimum of a bad-from-the-start
run *is* the bad value and the threshold rises with it.

The CONSECUTIVE requirement is the noise guard: a single noisy window is not
divergence.

CALIBRATION
===========
The thresholds were calibrated against REAL logs, not against intuition:

  NEGATIVE CONTROL (must NOT fire): df_lite's P4 craft run, 45,000 steps,
    the healthy run that produced the checkpoint every later experiment
    starts from. Its largest excursion above its own running minimum is
    0.53 nats, and its loss never exceeds 9.86 against ln(16384) = 9.70.

  POSITIVE CONTROL (must fire): the three deltakeep pretrain arms, whose
    loss series are archived as fixtures. All three fire; the earliest fires
    at step 270 of 5,444 - 5% of the run, which is where the waste stops.

Run `scripts/test_detect_divergence.py` to execute both controls plus a set
of synthetic edge cases.
"""
from __future__ import annotations

import math
import re

__all__ = ["DivergenceGuard", "analyse_series", "parse_log", "LOG_RE"]

# "step     20/120 loss 9.8591" (df_lite, padded) and
# "18:08:07   step 140/5444 loss 6.1627" (deltakeep, timestamped)
LOG_RE = re.compile(r"step\s+(\d+)/(\d+)\s+loss\s+([0-9]*\.?[0-9]+)")

MIN_EXCURSION = 1.0      # nats above the run's own best value
CONSECUTIVE = 3          # logged windows in a row
MIN_STEP = 200           # never judge the warmup
UNIFORM_MARGIN = 1.0     # nats worse than uniform


class DivergenceGuard:
    """Streaming guard. Feed it (step, running_loss); it tells you to stop.

    >>> g = DivergenceGuard(vocab_size=32000)
    >>> [g.update(s, l) for s, l in [(100, 10.0), (300, 9.0), (400, 11.5)]]
    [False, False, False]
    """

    def __init__(self, vocab_size: int,
                 min_excursion: float = MIN_EXCURSION,
                 consecutive: int = CONSECUTIVE,
                 min_step: int = MIN_STEP,
                 uniform_margin: float = UNIFORM_MARGIN) -> None:
        self.vocab_size = int(vocab_size)
        self.min_excursion = float(min_excursion)
        self.consecutive = int(consecutive)
        self.min_step = int(min_step)
        self.uniform_margin = float(uniform_margin)
        self.random_loss = math.log(self.vocab_size) if self.vocab_size > 1 else 0.0
        self.best = float("inf")
        self.streak_a = 0
        self.streak_b = 0
        self.n = 0

    def excursion_threshold(self) -> float:
        return self.best + self.min_excursion

    def uniform_threshold(self) -> float:
        return self.random_loss + self.uniform_margin

    def update(self, step: int, loss: float) -> bool:
        """Record one logged window. Returns True when the run has diverged."""
        self.n += 1
        loss = float(loss)
        if step >= self.min_step:
            # clause A: away from the run's own best value
            if self.best < float("inf") and loss > self.excursion_threshold():
                self.streak_a += 1
            else:
                self.streak_a = 0
            # clause B: worse than uniform
            if loss > self.uniform_threshold():
                self.streak_b += 1
            else:
                self.streak_b = 0
        if loss < self.best:
            self.best = loss
        return (self.streak_a >= self.consecutive
                or self.streak_b >= self.consecutive)

    def reason(self) -> str:
        which = []
        if self.streak_a >= self.consecutive:
            which.append(f"A(excursion>{self.min_excursion:.1f} above best "
                         f"{self.best:.3f})")
        if self.streak_b >= self.consecutive:
            which.append(f"B(worse than uniform {self.random_loss:.3f}+"
                         f"{self.uniform_margin:.1f})")
        return ("diverged: " + " AND ".join(which) +
                f" for {max(self.streak_a, self.streak_b)} consecutive windows")


def analyse_series(series, vocab_size: int, **kw) -> dict:
    """Analyse a [(step, loss), ...] series.

    Returns a dict with `diverged`, `fired_at_step` (None if it did not
    fire), `best_loss`, `final_loss`, `max_loss` and `n`.
    """
    g = DivergenceGuard(vocab_size, **kw)
    fired_at = None
    losses = [float(l) for _, l in series]
    for step, loss in series:
        if g.update(int(step), float(loss)) and fired_at is None:
            fired_at = int(step)
            break
    return {
        "diverged": fired_at is not None,
        "fired_at_step": fired_at,
        "best_loss": min(losses) if losses else None,
        "final_loss": losses[-1] if losses else None,
        "max_loss": max(losses) if losses else None,
        "n": len(losses),
        "excursion_threshold": g.excursion_threshold(),
        "uniform_threshold": g.uniform_threshold(),
    }


def parse_log(text: str):
    """Extract [(step, loss), ...] from a training log.

    Handles both the plain format and Kaggle's JSON-ish notebook log, and
    ignores EVAL/DONE val_loss lines (which are a different quantity).
    """
    hits = LOG_RE.findall(text)
    return [(int(s), float(v)) for s, _t, v in hits]
