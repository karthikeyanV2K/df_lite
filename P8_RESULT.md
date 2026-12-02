# P8 RESULT — the continuation to the end of the corpus, as computed

**One line:** the model improved by **+0.021 nats**, nine times less than
predicted; the learning-rate restart left the endpoint unchanged; and the
control arm failed its own improvement threshold, so **P8's causal claim is
NOT reinstated and the attribution is UNRESOLVED**.

Every number below is read from `runs/p8_verdict.json` and
`runs/p8c_verdict.json` — computed by `runs/_p8_verdict.py` and
`runs/_p8c_verdict.py` from the published artefacts, not written by hand.

| | |
|---|---|
| registered before the run | `P8_PREREG.json` (9 gates) and `P8C_PREREG.json` (5 gates, registered while P8 was still training) |
| the registered read | P4's harmonized estimator, 20 fixed windows, seed 12345, **both checkpoints measured in ONE session** on 2×T4 |
| artefacts | `karthikeyanv2k/p8-craft-61k-s61035` and `family-acc1/p8c-const-61k-s61035-family-acc1` (both public) |

---

## 1. THE HEADLINE

| | P8 (restarted cosine) | P8c (constant 6.0e-05 floor) |
|---|---|---|
| harmonized val loss @ 45,000 | 3.278688 | 3.278688 (same checkpoint, same read) |
| harmonized val loss @ 61,035 | **3.257519** | **3.259750** |
| improvement | **+0.021169 nats** | **+0.018938 nats** |
| registered prediction | +0.1881 nats (band 3.0166–3.1644) | band 3.10–3.19 |
| prediction missed by | **9×** | outside the band |
| delta(P8 − P8c) | **−0.002232 nats → NOT_SEPARABLE** | |

**The two schedules ended in the same place.** The 2.493× learning-rate
restart caused a transient bump (the trainer's eval rose +0.12 nats above
the pre-seam reference at step 47,000) that fully annealed away; at the
endpoint the arms differ by 0.0022 nats — ten times inside the registered
separation threshold, and twenty times inside the instrument's own
draw-to-draw spread (0.037–0.047 nats, measured twice at the 45,000 seam).

**The model was nearly converged.** At the finished cosine's floor, the
extra 525,434,880 tokens bought ~0.0012 nats per 1,000 steps — eight times
flatter than the pre-seam tail slope of −0.0100 that the prediction was
extrapolated from. Both arms' improvements agree with each other to 0.002
nats, which is the strongest internal evidence that this is the corpus's
floor for this model, not noise.

## 2. THE GATES, AS COMPUTED

### P8 (thresholds from P8_PREREG.json)

| gate | status | measured |
|---|---|---|
| G0 estimator calibration | **PASS** | \|old 3.278688 − P4 3.2787\| = 0.000012 |
| G1 the extra tokens helped | **FAIL** | +0.021169 nats vs ≥ 0.05 required |
| G2 the gain has the predicted size | **FAIL** | +0.021169 vs the 0.1–0.3 band |
| G3 the gain generalises | **PASS** | 200-window CI [−0.027399, −0.022103], wholly below zero — **the improvement is real, just small** |
| G4 generation does not regress | **PASS** | greedy copy8 0.746 → 0.765; top-k50 0.000 |
| G5 frozen behavioural read | **PASS** | newlines 0.000% → 0.000%; task accuracy 0.0000 → 0.0000 (1,600 predictions) |
| G6 run integrity | **PASS** | final step, finite losses, tokenizer sha, rng restored, tokens total, resume sha — all ok |
| G7 seam diagnostic | **FAIL** | branch **RESTART_BUMP**: pre-seam 3.247622, max post-seam 3.369374 (+0.1218), 17 post-seam evals |
| G7lr logged LR = registered schedule | **FAIL** | 17 mismatches, all ≤ 1.0e-8 absolute (≤ 7.2e-5 relative) — see the disclosure below |
| G8 capacity gap | NOT_RUN | the 44M base continuation is registered as P9 |

**Verdict: FAIL — failed gates G1, G7** (and G7lr, and G2).

### P8c (thresholds from P8C_PREREG.json)

| gate | status | measured |
|---|---|---|
| C0 estimator has not drifted | **PASS** | 0.000012 |
| C1 the control arm is sound | **PASS** | step 61035 ok; finite losses; tokenizer ok; **rng restored (parsed from the ORIGINAL training log)**; tokens 1,999,994,880; resume sha = the registered start; **learning rate exactly 6.00e-05 on every logged step** |
| C2 the constant floor improved the model | **FAIL** | +0.018938 vs ≥ 0.050 |
| C3 the endpoint comparison | **PASS** (branch recorded) | delta −0.002232 → **NOT_SEPARABLE** |
| C4 no regression | **PASS** | the registered failure mode is copy8 RISING (P7's copy-loop pathology); it fell (0.627), and newlines/task accuracy did not regress |

**Decision: UNRESOLVED.** The registered rule says: *if C2 fails, the two
arms disagree and the honest report is that the attribution is unresolved —
say exactly that.* P8's causal claim is therefore **NOT reinstated**, and
because G7 said RESTART_BUMP, the claim **remains withdrawn per P8's own
registration**. What replaced it is the measured sentence at the top of
§3.

A code/contract mismatch was found and fixed BEFORE the verdict was
computed (P8's read was still queued at the time): the original ordering
could have printed SUPPORTED on a failed C2 when the endpoints matched.
The fix and its proof are in the self-test (CASE 3b, 16/16).

## 3. WHAT IS TRUE NOW (the sentences the record carries)

1. **The 126M craft model, continued from step 45,000 to step 61,035 on the
   2B-token corpus, improved by +0.021 nats (3.2787 → 3.2575), and the
   improvement is real (G3: 200-window CI entirely below zero) but
   nine times smaller than predicted.**
2. **Holding the learning rate constant instead of restarting it produced
   the same endpoint (3.2598 vs 3.2575) — the restart bought nothing
   measurable and cost nothing.**
3. **The prediction from the tail slope was wrong by 9×** — the model was
   nearly converged, which is itself a finding: at 1.475B tokens the craft
   model had taken most of what this corpus gives it.
4. **The one behavioural difference:** the restarted arm's greedy copy8
   ROSE (0.746 → 0.765) while the constant-floor arm's FELL (0.746 →
   0.627). Identical loss endpoints, different behaviour — the schedule
   changed what the model does, not how well it predicts.
5. P8's causal claim ("more tokens made the model better") **stays
   withdrawn**: it was withdrawn by G7's RESTART_BUMP before the control
   ran, and the control's C2 failure means it is not reinstated.

## 4. DISCLOSURES (made before being asked)

- **G7lr's 17 mismatches.** The registered threshold is "zero mismatches",
  and there are 17 — all ≤ 1.0e-8 absolute (≤ 7.2e-5 relative), e.g. step
  46,000 logged 1.3935361e-04 vs computed 1.3934360e-04. The gate FAILS as
  registered and is not reinterpreted. The magnitude is ~1,000× larger than
  float32 rounding and ~7 orders below any LR difference that could change
  training; the likely cause is where in the trainer the value was stored
  relative to where the verifier recomputes it. The mechanism is not
  established and is not needed for any conclusion above.
- **The registered read is a recovery read.** Both training sessions
  REACHED step 61,035 (`ranks rc=[0, 0] wall=567.0 min`) and then died in
  the original read phase (`ModuleNotFoundError: No module named
  'ckpt_utils'` — the shipped sources were missing two imported modules).
  The checkpoints were recovered from the kernels' Output tabs,
  sha256-verified, re-uploaded, and read by kernels that run the SAME
  registered cells. P8c's `rng restored: True` is parsed from the ORIGINAL
  training log that travelled with the checkpoint. Full incident record:
  `P8_STATUS.md` §5.
- **P8c's endpoint is outside its registered band [3.10, 3.19]** —
  reported by the verdict computer, not explained away.
- **The decision is one-shot.** The comparison was computed once from the
  published artefacts; the branch is reported as computed.

## 5. COST

| | |
|---|---|
| P8 training session | 567 min × 2 T4 |
| P8c training session | ~570 min × 2 T4 (family-acc1, consented) |
| two recovery-read sessions | ~15–20 min each |
| cash | **$0** |
| total | ~19.1 GPU-hours, all Kaggle free tier |

## 6. WHAT THIS MEANS FOR WHAT'S NEXT

- **P9 (the 44M base continuation) is now questionable in the same way:**
  its registered prediction extrapolated the same kind of tail slope. If
  it runs, its G1 threshold should expect a small gain — or better, the
  run should be registered as a SEAM control pair from the start.
- **The 350M scaling point remains the only path to a bigger gain**, and it
  remains out of reach on the current quota.
- **The cheapest real improvement is data, not steps**: both arms show the
  2B-token corpus is nearly exhausted for this model at this schedule.
  A cleaner or larger corpus is worth more than another 525M tokens of the
  same one.
