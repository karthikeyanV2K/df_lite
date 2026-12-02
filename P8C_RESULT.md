# P8C RESULT — the constant-floor control, as computed

**One line:** the control arm is sound (C0/C1 PASS), it improved the model
by only **+0.0189 nats** (C2 FAIL, registered ≥ 0.050), and its endpoint is
statistically identical to P8's (delta −0.0022 → NOT_SEPARABLE) — so the
attribution is **UNRESOLVED** and P8's causal claim is not reinstated.

Every number below is read from `runs/p8c_verdict.json` (computed by
`runs/_p8c_verdict.py`); the thresholds are read from
`P8C_PREREG.json`'s machine block, so the verdict cannot drift from the
registration.

| | |
|---|---|
| registered | 2026-12-02, **while P8 was still training**, 0 GPU-hours spent on it |
| trainer | `train/pretrain_const.py` — GENERATED from the pinned `train/pretrain.py`; the gate proves the two return bit-identical LRs for all 61,036 steps under `cosine`, and exactly 6.0e-05 under `const_floor` |
| account | family-acc1 (30 h, never used; owner's consent given 2026-12-02) |
| dose | identical to P8: same checkpoint bytes, same corpus, same 525,434,880 tokens, same batch, same seed, same data stream |
| artefacts | `family-acc1/p8c-const-61k-s61035-family-acc1` (public) |

## The gates

| gate | status | measured | threshold |
|---|---|---|---|
| C0 estimator calibration | **PASS** | \|3.278688 − 3.2787\| = 0.000012 | ≤ 0.020 |
| C1 control arm sound | **PASS** | step 61035; losses finite; tokenizer ok; **rng restored** (parsed from the original log); tokens 1,999,994,880; resume sha = `e6d9fd60…`; **lr = 6.00e-05 on every logged step** | all 7 true |
| C2 constant floor improved the model | **FAIL** | +0.018938 nats (3.278688 → 3.259750) | ≥ 0.050 |
| C3 endpoint comparison | **PASS** | delta(P8 − P8c) = **−0.002232** → **NOT_SEPARABLE** | \|δ\| ≤ 0.02 |
| C4 no regression | **PASS** | greedy copy8 0.746 → 0.627 (the registered failure mode is copy8 RISING); newlines 0.000%; task accuracy unchanged | see prereg |

**DECISION: UNRESOLVED** — per the registered rule: *if C2 fails, the two
arms disagree and the honest report is that the attribution is unresolved.*

## What the control established

1. **The endpoint does not depend on the schedule.** Restarting the LR at
   2.493× the floor or holding it at the floor produced endpoints 0.0022
   nats apart — inside the instrument's own repeatability (0.037–0.047 nats
   draw spread, measured twice) and ten times inside the registered
   separation threshold.
2. **The model was nearly converged.** 525M more tokens bought +0.019 nats
   at a constant floor (0.0012 nats/1k steps vs the pre-seam tail slope of
   −0.0100). The same was true under the restart (+0.021). The two arms'
   agreement to 0.002 nats is the evidence.
3. **The restart's damage was transient.** The seam bump P8 showed
   (+0.1218 nats above the pre-seam reference at step 47,000) fully
   annealed; it left no endpoint trace.
4. **The schedule changed behaviour, not loss.** P8's greedy copy8 rose
   (0.746 → 0.765); P8c's fell (0.746 → 0.627). Identical endpoints,
   different models in kind.

## Disclosures

- **P8c's endpoint 3.2598 is OUTSIDE the registered prediction band
  [3.10, 3.19]** — reported by the verdict computer as computed.
- **A code/contract mismatch was fixed before the verdict was computed**:
  the original decision ordering could have printed SUPPORTED on a failed
  C2. The registration says a failed C2 means UNRESOLVED, so the code was
  corrected and the self-test gained CASE 3b (16/16) proving it. The fix
  landed while P8's read was still queued — before any endpoint existed —
  and is recorded in the git history (commit `2bfe928`).
- **The registered read was performed by a recovery kernel.** The original
  sessions both died in the read phase (a missing imported module, caught
  nowhere by the 163-check launch gate). The incident, the fix, and the
  gate that now closes the hole are recorded in `P8_STATUS.md` §5.
- **C3's source**: the two arms' own reads — the deterministic fixed-window
  estimator (20 windows, seed 12345) — assembled from TWO sessions.
  `runs/p8c/compare_read.json` (a single session measuring both endpoints)
  would make it a one-session measurement; the verdict DISCLOSES this
  rather than passing it off.
