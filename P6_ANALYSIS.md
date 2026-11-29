# P6 - training-side anti-repetition penalty: the honest reading
<!-- P7-WITHDRAWAL-BANNER:BEGIN -->

> #### ⚠ THE CENTRAL VERDICT IN THIS DOCUMENT IS **WITHDRAWN** (2026-11-29, by P7)
>
> The sentence **"the loop and the copy are the same circuit at this scale"** — and the numbered item that repeats it in §5 — is **not supported.** P7 took the decode-time route this verdict itself named, and found that removing the copy circuit does **not** break the repetition loop: the circuit was demonstrably gone (top-3 ablation gain **−71.1%**, exactly P5's registered C3; p(target) at copy positions 0.836 → 0.427) and the loop survived (copy8 **−0.039**, 95% CI [−0.176, +0.092]).
>
> **Every measurement in this document stands. Only the causal inference drawn from them is withdrawn.** The corrected statement is: *the repetition is a generic argmax attractor, and the induction circuit is one route into it, not the mechanism of it.*
>
> **Where the correction is written out:** `P7_RESULT.md` (the verdict), `PAPER.md` §5.5 (the correction), `P7_PREREG.json` (the interpretation table that required it), `LESSONS.md` §0 and §6.5.
>
> **What survives:** every measurement, every gate verdict, and the practical answer this document reached — *the decoding fix is the answer* — which P7 **reinforced** (decode-time circuit intervention copy8 −0.193; the trivial `no_repeat_4gram` decoder −0.742).
>
> **What was wrong:** the *causal inference*. The penalty broke the loop and destroyed the circuit **together**, and P6 read that conjunction as identity. P7 separated them, and they are not the same thing.
>
> This file is hand-written and is otherwise **unchanged**: the diagnosis, the bias directions, and the statements of what the run cannot support all stand. `scripts/p6_withdrawal_banner.py --check` verifies that this banner is the only addition and that the body is unchanged since it was blessed.
<!-- P7-WITHDRAWAL-BANNER:END -->

**Status: CLOSED.** Companion to the machine-generated `P6_RESULT.md`.
Pre-registration: `P6_PREREG.json` (written before any arm was trained;
amendments A1-A10, all pre-dating the first arm). Gate script
`scripts/p6_report.py` (sha `79744ac7...`, pinned by amendment A3 - NOT
modified). This file adds the diagnosis, the bias directions, and the
statement of what the run cannot support. It decides nothing; it reads the
same artefacts the report reads.

**Verdict in one line: the training-side penalty breaks the loop (G1 PASS,
copy8 -0.746 [-0.811, -0.680], McNemar p=0.0010) by **destroying the induction
circuit** (G3 FAIL: acc1 0.674 -> 0.040, top-3-head ablation gain drop
69.5% -> -6.0%), and it is **not free** (G2 FAIL: +0.061 nats registered,
+0.135 nats at matched steps); the decoding fix gets a *better* copy8 for
free, so the registered answer stands - the loop and the copy are the same
circuit at this scale.**

<!-- P7-WITHDRAWAL-INLINE:BEGIN -->

> ⚠ **WITHDRAWN by P7 (2026-11-29).** The last clause — *"the loop and the copy are the same circuit at this scale"* — **is not supported.** Every measurement in this line stands; only that causal inference is withdrawn. See the banner at the top of this file and `P7_RESULT.md`.
<!-- P7-WITHDRAWAL-INLINE:END -->

Cost: 4 arms, ~4.6 h of training inside a ~14.4 h Kaggle session. Reads: 0
GPU-h (all circuit and copy-pressure reads are CPU float32, byte-identical
across the 5 parallel reads).

---

## 1. The gate table, and what each verdict actually means

| gate | verdict | measured | what it means |
|---|---|---|---|
| G0 implementation validity | **FAIL** | A0 1452/2000 steps; copy-position rate A0 0.0066 / A1 0.0063 / A2 0.0063 / A3 0.0013 vs the registered band [0.00794, 0.03178] | **Neither cause of this failure is an intervention defect.** Section 2. |
| G1 loop broken (PRIMARY) | **PASS** | copy8 delta -0.746 [-0.811, -0.680]; McNemar p=0.0010 | The behavioural effect is real, large and resolved. |
| G2 quality retained | **FAIL** | A1 3.3362 vs A0 3.2754 = **+0.0608 nats** (threshold +0.05) | The penalty costs quality. At matched steps it costs **+0.135 nats**. Section 3.2. |
| G3 circuit survives | **FAIL** | acc1 0.0404 (need >= 0.50); gain 2.8254 (need >= 4.0); top-3 ablation gain drop **-5.97%** (need >= 40%) | The mechanism that does the copying is gone. The control's was not. |
| G4 control stable | **FAIL** | copy8 |d| 0.041 (<=0.05) OK; val |d| 0.0033 (<=0.02) OK; **loop rate |d| 20.0 pts** (need <=5) | The control drifted toward *more* looping, so A1's advantage is **overstated**. And by G4's own registered wording, **no claim of the form "A1 beats the craft checkpoint" may be made.** |
| G5 distribution moved | **PASS** | p(target) at k=8 copy positions: A1 **0.0138** (need <= 0.50); craft 0.8363, A0 0.8357 | The penalty did exactly what it was designed to do to the model's conditional distribution. |

Registered interpretation table (`P6_PREREG.json ->
interpretation_rules_registered_in_advance`), the row that was selected:

> **G1 PASS / G3 FAIL** -> "The loop and the copy are the same circuit at this
> scale: you can have one without the other. The decoding fix is the answer.
> The training-side route would need a different mechanism - exposure to the
> model's own generations, or a decode-time intervention on the circuit
> itself - and this experiment says not to try more lambda/k values."

Section 5 shows that this row is still the correct reading of the data.

---

## 2. G0: two causes, and neither one is "the intervention was wrong"

G0 failed on two clauses at once. They have completely different characters
and they are proved separately.

### 2.1 Cause A (real, material): the control was truncated by the wall-clock guard

The registered schedule is 2,000 steps per arm. The arms actually ran:

| arm | lambda | k | steps | wall (min) | first-step throughput | last-step throughput |
|---|---|---|---|---|---|---|
| A0 | 0 (control) | 8 | **1452** | 97.65 | **4,524 tok/s** | 12,287 tok/s |
| A1 | 16 | 8 | 2000 | 63.57 | 17,334 tok/s | 14,577 tok/s |
| A2 | 64 | 8 | 2000 | 61.16 | 17,432 tok/s | 14,545 tok/s |
| A3 | 64 | 16 | 2000 | 54.07 | 17,549 tok/s | 20,365 tok/s |

The session log (`runs/_p6_session_log.txt`, extracted from the downloaded
Kaggle log) shows the launch order was **A0 -> A1 -> A2 -> A3**, every arm
with `--max_minutes 95`, `--seed 424243` and the same `--data`.

A0 ran **first**, paid the session's cold-cache cost for the 4 GB corpus
(4,524 tok/s against 17,334 for the very next arm), and then hit the
95-minute wall-clock guard at step 1452. The three treatment arms ran with
the corpus already in the page cache and finished comfortably inside the
budget.

**This is a confound, and it is the worst possible one: the control is the arm
most likely to be truncated.** Proof scripts:
`runs/_diag_p6_arm_order.py`, `runs/_extract_p6_log.py`.

### 2.2 Cause B (reference-precision artefact): the band is narrower than the error of the measurement it is built on

The registered G0 clause compares the measured training-time copy-position
rate against **1.59%**, "the offline prevalence", within a factor of 2, i.e.
the band **[0.795%, 3.18%]**.

That 1.59% came from a **48-window** measurement (`repeat_prevalence.json`:
`windows=48`, `seed=424243`). Measured over 1,000 windows on the real corpus:

| k | true rate (1,000 windows) | 48-window reference | 48-window bootstrap 95% CI | P(a 48-window run gives >= the reference) | is the TRUE rate inside the G0 band? |
|---|---|---|---|---|---|
| 8 | **0.00619** (SE 0.00008) | 0.01589 | [0.00262, 0.01243] | **0.003** | **NO** |
| 16 | **0.00166** (SE 0.00004) | 0.00368 | [0.00014, 0.00527] | 0.026 | **NO** |

The reference's own 95% interval is *wider* than the band the gate uses, and
it does not contain the true rate at its low end. The 48-window draw that
produced 1.59% was a ~1-in-333 tail draw; the band was then built around that
tail draw, so the band excludes the truth.

**All four arms are statistically consistent with the true rate:**

| arm | measured rate | 95% CI | consistent with 0.00619? |
|---|---|---|---|
| A0 | 0.00664 | [0.00518, 0.00734] | yes |
| A1 | 0.00630 | [0.00533, 0.00717] | yes |
| A2 | 0.00630 | [0.00534, 0.00715] | yes |
| A3 (k=16) | 0.00132 | [0.00121, 0.00222] | yes (vs 0.00166) |

**The mask is not the problem.** The trainer's `copy_mask_batch` (1025-token
rows) and the prevalence script's `copy_mask` (1024-token rows) were
re-measured on the same 200 real windows: they agree to a factor of
**1.001**. Two implementations of the same rule, the same corpus, the same
windows, the same answer. Proof script:
`runs/_diag_p6_copypos_rate.py`; the precision analysis:
`runs/_diag_p6_g0_reference.py`.

### 2.3 Independent confirmation that the intervention fired, and fired on the right positions

This is the part that decides whether G0's failure matters:

- **A0's copy-position sequence is a byte-identical PREFIX of A1's and A2's**
  (all 58 logged steps: A0 6,309 hits == A1's first 58 lines == A2's first
  58 lines). Same mask, same data windows, same order - exactly what the
  control is for. A3 differs, as it must (it masks k=16 positions).
  Proof script: `runs/_verify_p6_claims.py`.
- `SELFTEST PASS` x4 in the session log, with the mask hand-check
  `[0,0,0,0,0,0,0,0,1,0] OK`.
- **G5 PASS**: the model's mean probability of the true token at k=8 copy
  positions fell from 0.836 (craft) and 0.836 (A0) to **0.0138** in A1.

So the penalty fired, it fired on exactly the positions the control saw, and
it moved the distribution it was designed to move. G0's failure is a
**session-ordering confound** plus a **reference that is noisier than its own
band**. It is not evidence that the intervention was wrong.

---

## 3. Bias directions: which way does each defect push the conclusion?

### 3.1 G1 (primary) - the step-count confound pushes AGAINST the treatment

A1 ran 2,000 steps; A0 ran 1,452. If extra natural-text fine-tuning reduced
copying, A1's -0.746 could be partly "more training" rather than "the
penalty".

**It is not.** The control is the evidence: 1,452 steps of the *same* natural
text moved copy8 from craft's 0.746 to **0.786** - nominally *up*, not down
(paired CI [-0.116, +0.032], not significant). Natural-text training does not
reduce self-copying; that is why P6 exists.

And the magnitude has room: the entire drift G4 detected is 0.041 copy8 and
20 loop-rate points. G1's effect is **-0.746 copy8 and -55 loop-rate
points** - about **18x** the entire range the control drift could account
for, and **55/20 = 2.75x** on the loop rate. Even if the whole control drift
were attributed to A1 (which would be the maximum possible distortion, and
would be wrong), the effect survives.

**G1 PASS is safe.**

### 3.2 G2 - the truncation makes the penalty look CHEAPER, so G2 FAIL is conservative

A0 was cut off while still improving: 3.2552 at step 500, 3.2493 at step
1,000 (training-time evaluator), stopped at 1,452. A completed A0 would have
a **lower** val loss than the one the gate scored. A0's registered 3.2754 is
therefore an **overestimate**, and the measured penalty cost of +0.0608 nats
is a **lower bound**.

The honest comparison is at **matched steps** - same evaluator, same data,
same seed, both arms still running:

| step | A0 | A1 | penalty cost |
|---|---|---|---|
| 500 | 3.2552 | 3.4174 | **+0.1622 nats** |
| 1000 | 3.2493 | 3.3846 | **+0.1353 nats** |

The registered gate compares A1@2000 against A0@1452, which mixes the
penalty's cost with A1's 548 extra steps of recovery. At equal compute the
penalty costs **0.135-0.162 nats - 2.7x to 3.2x the 0.05 materiality
threshold**, not 1.2x.

**G2 FAIL survives, and it is understated.** The same is true, worse, for A2
(+0.087) and A3 (+0.173 on the harmonized estimator; A3's training-time val
loss was still *rising* at step 2,000: 3.3457 -> 3.5613).

### 3.3 G3 - the step difference cannot explain it, because the control has the circuit

G3 is the registered mechanism gate: the induction circuit must still be
present, still be deployed, and still be causal.

| checkpoint | acc1 | gain | top-3 ablation gain | **gain drop** | placebo gain | harmonized val |
|---|---|---|---|---|---|---|
| craft | 0.6551 | 9.5028 | 2.7449 | 71.11% | 9.4084 | 3.2787 |
| **A0 (control)** | **0.6736** | **9.7073** | 2.9616 | **69.49%** | 9.6326 | 3.2754 |
| A1 | 0.0404 | 2.8254 | 2.9939 | **-5.97%** | 2.8447 | 3.3362 |
| A2 | 0.0340 | 2.8120 | 3.0924 | -9.97% | 2.8108 | 3.3625 |
| A3 | 0.0931 | 1.9032 | 2.3783 | -24.96% | 1.9590 | 3.4486 |

Read the A1 row carefully. **A1's top-3-head ablation gain (2.9939) is
LARGER than its own un-ablated gain (2.8254)**, and its placebo gain (2.8447)
is indistinguishable from it. In the control and in craft, ablating the top
induction heads removes ~70% of the gain - that is what "causal" means here.
In A1 it removes **nothing**; there is no head left that carries the effect.

**A0 - with 548 FEWER steps than A1 - has a fully working circuit** (acc1
0.6736, drop 69.49%). So the circuit was not destroyed by "training on this
corpus for 2,000 steps". It was destroyed by the **penalty**. That is the
cleanest possible control for G3.

**G3 FAIL is real, and it is the finding.**

### 3.4 G4 - the drift is real, and it points the wrong way for A1

G4's registered rationale is explicit and it is honoured here: *"G4 failing
does NOT void A1-vs-A0 (A0 is the control for that comparison), but it does
void any claim of the form 'A1 is better than the craft checkpoint'."*

The registered directional caveat: *"if A0 drifts toward MORE looping, A1's
measured advantage is overstated."* **A0 did drift toward more looping**:
loop rate 55.0% vs craft's 35.0% (+20 points, threshold 5), copy8 0.786 vs
0.746 (+0.041, within the 0.05 tolerance). Val loss stayed put (|d| 0.0033).

So: A1's advantage over the control is **overstated** by the registered
caveat, and the claim "A1 is better than the craft checkpoint" is **void**.
Stated honestly, and it costs nothing, because the claim was never needed:
the registered verdict is about A1 vs A0, not A1 vs craft.

---

## 4. The dose-response, which is why the verdict says "not more lambda/k"

| arm | lambda | k | copy8 | loop rate | longest repeated phrase (words) | distinct-2 | harmonized val |
|---|---|---|---|---|---|---|---|
| A0 | 0 | 8 | 0.786 | 55.0% | 39.6 | 0.160 | 3.2754 |
| **A1** | **16** | **8** | **0.040** | **0.0%** | **10.6** | **0.593** | **3.3362** |
| A2 | 64 | 8 | 0.085 | 0.0% | 15.1 | 0.562 | 3.3625 |
| A3 | 64 | 16 | 0.119 | 0.0% | 12.2 | 0.546 | 3.4486 |

All three treatment arms beat the control on the primary metric (copy8
deltas -0.746, -0.701, -0.667; all CIs exclude 0; all McNemar p = 0.0010).

But **A1 - the smallest dose - is the best on both axes**: lowest copy8, and
the lowest val loss. Quadrupling lambda to 64 made the copy rate *worse*
(0.085 vs 0.040) and the quality *worse* (3.3625 vs 3.3362). Moving the mask
to k=16 was worse still on quality (3.4486, and still climbing at step 2,000).

This is a clean, registered-consistent negative result: **the knob is already
past its useful setting at lambda=16.** More penalty does not buy more loop
suppression; it buys more damage.

---

## 5. What the run CAN support

1. **The training-side penalty breaks the loop.** G1 PASS: copy8 0.786 ->
   0.040, loop rate 55.0% -> 0.0%, longest repeated phrase 39.6 -> 10.6
   words, McNemar p=0.0010, paired bootstrap CI [-0.811, -0.680]. The step
   confound runs against this conclusion (3.1), and the effect is 18x the
   control drift.
2. **The penalty fired on the right positions and moved the right
   distribution.** G5 PASS (p(target) 0.836 -> 0.0138); A0's copy-position
   sequence is a byte-identical prefix of A1's and A2's; selftest PASS x4.
3. **The loop and the copy are the same circuit at this scale.** G3 FAIL with
   a healthy control: acc1 0.674 -> 0.040, and the causal ablation stops
   working (-5.97%). You can have the loop without the copy, but you cannot
   have a cheap fix for the loop that keeps the copy.
   <!-- P7-WITHDRAWAL-INLINE:BEGIN -->

   > ⚠ **WITHDRAWN by P7 (2026-11-29).** The inference — *"same circuit"* — **is not supported.** The measurements above stand. Removing the circuit at decode time did **not** break the loop (copy8 −0.039, CI [−0.176, +0.092]) while the circuit was demonstrably gone (−71.1% gain reduction). The repetition is a generic argmax attractor; the induction circuit is one route into it, not the mechanism of it. See `P7_RESULT.md`.
   <!-- P7-WITHDRAWAL-INLINE:END -->

4. **The penalty is not free.** G2 FAIL, and understated at matched steps
   (0.135-0.162 nats, 2.7-3.2x the threshold).
5. **lambda=16/k=8 is already past the useful setting.** Section 4. More
   lambda/k is not the next move.

## 6. What the run CANNOT support

1. **"A1 is better than the craft checkpoint."** Voided by G4's own
   registered wording, because the control drifted 20 loop-rate points.
2. **"The penalty is free" / "costs under 0.05 nats."** G2 FAIL.
3. **"A1 is the same model, less repetitive."** G3 FAIL: it is a different
   model, with the induction capability measurably gone.
4. **Any statement about A1 vs a *completed* A0.** The registered stopping
   rule forbids re-training an arm after a result exists; a second A0 run
   would be a new registered experiment with its own amendment. Every
   A1-vs-A0 comparison in this file is therefore read against the *truncated*
   control, with the bias direction stated.
5. **"G0 failed, therefore the implementation was wrong."** Section 2: the
   failure is a session-ordering confound plus a reference whose own 95%
   interval is wider than the band built around it.
6. **Anything about a different budget, corpus, model size or mask.** One
   corpus (4.0 GB), one model (126M), one budget (2,000 steps at 32,768
   tokens/step), one mask family.

---

## 7. The practical comparison that decides the recommendation

| | decoding fix (P6a) | training-side fix (P6 A1) |
|---|---|---|
| what changes | the sampler, at inference | 2,000 steps of training (65.5M tokens) |
| protocol | 20 prompts, max_new 150, seed 777123, CPU | 20 prompts, max_new 200, greedy, GPU |
| copy8 | **0.000** (temp 1.0) / 0.002 (temp 0.8 + top-k 50) | 0.040 |
| loop rate | **0.0%** | 0.0% |
| distinct-2 | **0.985** / 0.892 | 0.593 |
| quality cost | **zero** (weights untouched) | +0.061 nats registered, +0.135 at matched steps |
| induction circuit | **intact** (craft: acc1 0.655, causal drop 71.1%) | **destroyed** (acc1 0.040, causal drop -6.0%) |
| determinism | lost (unless `no_repeat_8gram`, which is a partial fix: copy8 0.064, 16/20 still repeat a word 8-gram) | kept (greedy) |

The protocols differ (max_new 150 vs 200), so the two copy8 columns are not
strictly comparable. The ordering is not close enough for that to matter:
under the *same* protocol as A1's own read (max_new 200, greedy) the
treatment arm's copy8 is 0.040 while greedy craft is 0.746; and the
sampling decoders reach copy8 0.000-0.002 without touching the weights at
all.

**The training-side penalty bought a worse copy8 than a temperature, and paid
for it with a destroyed circuit and a measurable loss of quality.**

The registered recommendation is therefore unchanged and is now measured
rather than assumed:

> **Use temperature 1.0 with top-k 50, or top-p 0.9.** The loops go to zero,
> the self-copy rate goes to ~0, diversity doubles, the induction circuit
> stays intact, and the quality cost is exactly zero.
>
> For factual use prefer **temp 0.8 + top-k 50** (copy8 0.002, still 0%
> loops): pure temperature 1.0 raises the factual-nonsense rate for a 126M
> model. If determinism is required, `no_repeat_8gram` is the only
> deterministic option that moves the needle, and it is a *partial* fix
> (0.064 copy8, 16/20 completions still contain a repeated word 8-gram)
> because the ban works on TOKEN 8-grams while the metric counts WORD 8-grams.

---

## 8. Four new transferable lessons

18. **Arm order is a confound, and a wall-clock guard makes the *first* arm
    the one that gets truncated.** A0 paid the cold-cache cost for a 4 GB
    corpus (4,524 tok/s vs 17,334 for the next arm) and hit the 95-minute
    guard at step 1452 of 2000; the three treatment arms then ran in 54-64
    minutes each. The confirmatory control is the arm most likely to be
    damaged. **Fix:** budget by *steps*, not by wall-clock; and if a
    wall-clock guard is unavoidable, run a throwaway warm-up arm before the
    confirmatory pair, or randomise arm order and re-register.
19. **A truncated control makes a quality gate read the wrong direction.**
    The registered G2 gate compared A1@2000 against A0@1452 and found
    +0.061 nats; the matched-step comparison finds **+0.135** (step 1000).
    The unmatched comparison understated the cost of the thing being
    evaluated by 2.2x. **Fix:** when arms ran different step counts, the
    only honest quality comparison is at a matched step, and it must be
    reported next to the registered one.
20. **A reference that is a small-sample point estimate can be noisier than
    the band built around it.** The G0 band [0.795%, 3.18%] came from a
    48-window estimate of 1.59% whose own bootstrap 95% CI is [0.262%,
    1.243%]; the true rate is 0.619%. The band excluded the truth, and the
    run was "invalidated" by a measurement error in the yardstick.
    **Fix:** every reference used in a gate must report the number of
    samples and its own confidence interval, and the band must be at least
    as wide as that interval. **And the standing rule:** when a gate fails,
    measure the *reference's* precision before concluding that the
    intervention was wrong.
21. **A control can certify that the treatment fired.** A0's copy-position
    sequence being a byte-identical prefix of A1's and A2's is a stronger
    statement than "the log says the mask was built": it proves the
    treatment and the control saw the same positions, in the same order, on
    the same data. Build controls that can be compared at the sequence
    level, not only in the summary.

---

## 9. What this closes, and what it opens

**Closed.** P6 is done. The training-side route is not the answer at this
budget, and the lambda ladder says so rather than the absence of a
successful arm.

**Open, and it is the registered next move.** The interpretation names two
routes: *exposure to the model's own generations*, or *a decode-time
intervention on the circuit itself*. The first is **P7**, and it must be
preregistered before any arm runs. Three things P7 must not inherit from P6:

1. The copy-position reference must be measured with enough windows to state
   its own CI (P6's was 48; 1,000 gives an SE of 0.00008).
2. The arms must be **step-matched**, and the wall-clock guard must not be
   able to truncate the control (see lesson 18).
3. P7's control must also be trained on the *self-generation* corpus, so the
   only difference between arms is the penalty - P6's control was on natural
   text and the treatment on natural text, which was correct there, but P7
   is about whether exposure changes what the circuit does, so exposure must
   be held constant across arms.

---

## 10. Reproduction

```powershell
cd X:\Ai\df_lite
$env:PYTHONIOENCODING="utf-8"

# the machine half (regenerates P6_RESULT.md from the downloaded artefacts)
python scripts\p6_report.py --runs kaggle\out_p6\dflite\runs\p6 --out P6_RESULT.md

# the diagnosis
python runs\_diag_p6_arm_order.py        # launch order, throughput, truncation
python runs\_diag_p6_copypos_rate.py     # the two mask implementations agree
python runs\_diag_p6_g0_reference.py     # the reference's own precision
python runs\_extract_p6_circuit.py       # the circuit table + copy pressure
python runs\_verify_p6_claims.py         # matched-step loss, prefix identity
```

Artefacts: `kaggle/out_p6/dflite/runs/p6/` (4 checkpoints, 4 arm logs,
`generation.json`, `p5_{craft,A0,A1,A2,A3}.json`,
`copy_pressure_{craft,A0,A1,A2,A3}.json`, `repeat_prevalence.json`,
`arm_status.json`, `artefact_manifest.json`).
Session log: `kaggle/out_p6/p6-anti-repetition-penalty.log` and its plain-text
extraction `runs/_p6_session_log.txt`.
Registered gates: `runs/_p6_gates.txt` (dumped from `P6_PREREG.json`).
