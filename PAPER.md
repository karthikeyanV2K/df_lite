# Repetition Is Not a Training Defect: What 1.47 Billion Tokens Buys at 44M and 126M

**A from-scratch, preregistered study on free compute**

**Status:** draft. Experiments P4, P5 and P6a are CLOSED and their verdicts are
final. Experiment P6 (the training-side counterfactual) is preregistered and has
not been run; every mention of it below is a prediction, not a result.

**Author / owner:** Karthikeyan (single author, single operator)
**Cost to produce:** $0 cash. 20.94 GPU-hours on Kaggle's free tier, ~15 minutes
of laptop CPU for the mechanistic reads.

---

## Abstract

We train two autoregressive transformers from scratch on an identical corpus with an
identical tokenizer and an **identical token budget of 1,474,560,000 tokens**,
differing only in capacity (43,724,288 vs 125,854,464 parameters) and in learning-rate
warmup length. We then ask three questions that are usually answered by assertion:

1. **Does capacity at a fixed token budget produce a measurable behavioural change?**
   It produces a small, honest loss gap (0.255 nats on a harmonized evaluator) whose
   *sign* is stable across 44 of 45 common evaluations and whose *magnitude grows*
   across the budget rather than closing.
2. **Is a canonical in-context-learning mechanism (the induction head) an emergent
   property of scale?** No. The 43.7M model, trained on exactly the same tokens,
   already contains a dominant induction head whose measured strength *exceeds* the
   126M model's best. Scale at this budget adds more weak induction heads (19 vs 5),
   not a stronger one.
3. **Is degenerate repetition a training defect to be fixed by a training penalty?**
   No — and we say so *before* running the penalty experiment, because we can already
   measure that the failure lives at decoding time. Greedy decoding produces a
   repeated 8-gram in 20/20 completions; temperature 1.0 with top-k 50 or top-p 0.9
   drives the self-copy rate to ~0 at zero training cost, because the failure is an
   **argmax attractor**, not a corrupted representation. We then ran the
   preregistered training-side counterfactual to find out what it costs: the penalty
   **does** break the loop (copy8 −0.746, 95% CI [−0.811, −0.680], McNemar
   p = 0.0010) — but it does so by **destroying the induction circuit** (second-copy
   accuracy 0.674 → 0.040; the top-3-head ablation that removes 69.5% of the
   circuit's gain in the control now removes **nothing**), it is **not free**
   (+0.061 nats registered, +0.135 nats at matched steps), and the smallest dose
   (λ = 16) beats every larger one on *both* axes. **The training-side fix buys a
   worse self-copy rate than a temperature, and pays for it with a destroyed
   capability.**
4. **Is the induction circuit therefore *what makes* the loop?** We thought so after
   P6, and **we were wrong, and we say so here.** P7 tested it directly — it removed
   the induction heads at decode time from a model that was never trained, 0 GPU-hours
   — and the loop **did not break**: the sentence-level loop rate went *up*, 35% →
   60%, and the per-prompt effect ranged from −0.720 to +0.445 copy8. The circuit was
   demonstrably gone (G3) and the placebo was not (G2). **The repetition is a generic
   argmax attractor; the induction circuit is one route into it, not the mechanism of
   it.** The best circuit intervention we found (conditional on an 8-token
   self-repeat trigger) reaches copy8 −0.193 [−0.285, −0.113] and makes 0 of 20
   completions worse — genuinely useful, and still 3.8× worse than four lines of
   decoder logic (`no_repeat_4gram`, copy8 −0.742, 0.0% loop rate).

The paper's fifth contribution is methodological and, we argue, the most transferable:
**a gate that reports success while the thing it guards is wrong is worse than no
gate.** Seventeen such gates were found and fixed across this project, including one that
wrote `leak_found: false` into a corpus manifest while a real train/eval leak ran
through the data, one that passed a Kaggle notebook whose embedded modules could
not be imported, and one whose "guard" was a tautology that could never be true. A
nineteenth fault, found later, is the one every researcher meets eventually: **a
tool that prints a credential error is not evidence about the credential** — our
Kaggle CLI refused every command by calling a live token "expired", while a sibling
endpoint answered HTTP 200 with the same token and the same headers (§7.1g). We
give the general recipe we converged on: check the artefact, not
the report; prove every fix against the real artefact; and require a negative control
for every gate. Two of the sixteen were found only *because* a preregistered gate
failed and we measured the yardstick instead of the treatment: **a reference that is
a small-sample point estimate can be noisier than the band built around it**, and
**the first arm in a session pays the cold-cache cost, so a wall-clock guard
truncates whichever arm ran first**. P7 added a seventeenth instance with a twist
that matters: **a diagnostic can lie too, not only a gate** — and a selftest that
exercises a *look-alike* of the code that will actually run proves nothing (§7.1c).

A **sixth** contribution follows from an independent second project with a
different architecture, a different corpus and a different failure (§7.1e):
**a cheap measurement is not a weaker version of an expensive one — it is a
different measurement, and it can be wrong in ways the expensive one never is.** A
36-minute probe appeared to prove that a divergent pretraining run trains stably at
a 10× smaller learning rate; the full 5,444-step run at that same learning rate
**diverged anyway**, because the probe had been ~1.9× too short to reach the
failure it was meant to exclude and had ended +0.289 nats above its own running
minimum without ever coming back down. Two more instances followed: a probe fed
**local token ids instead of the published ones** (three different tokenizers on one
machine) reported a uniform 10.07-nat loss with NaNs and degenerate text, caught only
by an arithmetic reconciliation that could not be fudged; and a gate asserting a
state-norm bound of **200** while the trajectory's largest value was **19.5**,
because it measured a random-init model on random noise while the failure needed a
trained model on real data. The transferable rules: **a probe's length must be
justified by the failure's timescale and its result judged by its shape, not only its
endpoint**; **a caveat on the page does not neutralise a conclusion that ignores
it**; **your local copy of a published artefact can drift from the published one**;
and **a gate's scope must cover the conditions in which the failure occurs**. A slow
drift in which every individual optimizer step still improves the loss is **not a
catastrophe** — and the geometry probe that followed showed it is **not a flat
direction either**, but a **curved** one.

A **seventh** contribution follows from the same second project, and it is the
one we would most like a reader to take (§7.1f): **a mechanism hypothesis needs a
control cell, and a control cell is only as good as the measurement it controls.**
The "flat direction" hypothesis for that project's slow drift was preregistered
with a **random direction of the same length** as a *mandatory* control. The
first version of the probe did not run it — it measured a curve that rose and
called it "flat". When the control finally ran, the hypothesis **died**: the
drift direction raises the loss **several times more** than random directions of
the same length. Getting to a control that could be believed took **six
defects** — five in the measurement and one in the record — each found by a
*check* rather than by reading, none of which raised an exception: a **tied
parameter** that silently voided an entire group of the experiment (the group
moved nothing and reported exactly **+0.0000**, which was read as a finding); a
**double-counted tensor** that put every length and every cosine — *and the
control cell itself* — in the wrong space; a consistency check that compared two
**different objectives**; a **sign-flipped central difference** whose magnitudes
were right and whose signs were exactly inverted, which manufactured a
spectacular "~200% physical inconsistency" where the two numbers actually agreed
to **better than 1%**; a reconciliation table that **mixed its own objectives** —
the exact mistake it was written to expose; and an artefact that carried a
**field it never filled** while the write-up quoted three checkpoints. The
transferable rules: **a mechanism hypothesis needs a control cell**; **a zero in
a decomposition probe is more often a broken probe than an inert group**; **"the
corrected probe" is not a state a project reaches once**, and a gate that has
never been seen to fail is a gate nobody has tested; **name the objective of
every number**, including the ones inside your own reconciliation table; **an
artefact must name the code that produced it**; and **a record that cannot be
checked with one command is not a record, it is a folder**.

An **eighth** contribution closes the loop that the seventh opened, and it is
the one we would most want a reader to steal: **a paradox is not settled by an
argument — it is settled by reconstructing the thing that actually happened.**
That project's trajectory's loss *rises* while a single optimiser step *lowers*
it, and no amount of reasoning about the two numbers could reconcile them. What
did reconcile them was **replay**: the trainer's data policy was seeded and
deterministic, so its **exact** next batch could be replayed rather than
approximated, the real step recomputed with the checkpoint's own optimiser
state, and the held-out loss measured before and after — **0 GPU-hours**. The
answer was **the data is exonerated**: the trainer's own next step is downhill
at every checkpoint, exactly like a fixed comparison batch, so the rise is the
**accumulation**. The best evidence was a control arm — **wiping the stored
momentum made the step more downhill at 3 of 3 checkpoints** — which identifies
the momentum-versus-gradient gap as the *coupling* that turns a locally-good
step into a globally-rising trajectory.

It did not come out cleanly, and that is the point. The probe's **first** full
run **failed its own cross-artefact gate** at all three checkpoints, because
PyTorch's `Optimizer.load_state_dict` keeps the saved state **tensors by
reference** and `opt.step()` mutates them **in place** — so every arm that
loaded the same checkpoint's optimiser state advanced a **shared** momentum,
and the arm that zeroed the momentum destroyed it for the arm after it. Every
check *inside* each probe agreed with itself; only the check against an
**independent** measurement could see that both were wrong in the same way.
**An internal consistency check is not a correctness check.** The failed
artefact is preserved, the four-way interpretation was **registered before the
arms ran** and is computed by code from the artefact, and the rules are: **a
control that fires is worth more than a run that passes**; **copy a saved state
before you load it into something that will mutate it**; **a gradient must be
computed at the state it claims to describe**; **preserve the artefact of a
failed run**; and **register the interpretation before the experiment, and
compute it**.

---

## 1. Introduction

Small language models are usually trained to be *good enough*. Our interest was
different: we wanted a model small enough to read on a laptop, cheap enough to train
repeatedly, and simple enough that every parameter and every mechanism could be
accounted for — a **research instrument** rather than a product.

The compute constraint was real and absolute: **$0 cash**, and a prohibition on using
the family laptop's GPU. The only accelerator available was Kaggle's free tier, which
provides 30 GPU-hours per week per account and allows five concurrent CPU sessions.
Everything in this paper was produced inside that budget.

Two properties of that setting shaped the science rather than merely constraining it:

* **Repeated failures are affordable.** An experiment that errors out costs an hour,
  not a grant. This let us preregister and then *correct the record* in public.
* **Silence is the default.** A free tier does not send you a bill when something
  silently goes wrong. It just produces a null result three weeks later. This turned
  out to be the single largest threat to the integrity of the work, and Section 7 is
  about it.

### 1.1 Contributions

| # | Contribution | Evidence |
|---|---|---|
| C1 | A fixed-token-budget comparison of a 43.7M and a 126M model trained from scratch on an identical corpus | P4, `P4_RESULT.md` |
| C2 | A white-box read showing the induction circuit is **already present and stronger per-head** at 43.7M — a negative result about emergence | P5, `P5_RESULT.md` |
| C3 | A measurement showing degenerate repetition is an **argmax attractor** resolved at decoding time, not a representation defect | P6a, `data/curves/DECODE_SWEEP.md` |
| C4 | A preregistered training-side counterfactual, run and closed: the penalty breaks the loop **by destroying the induction circuit**, costs 0.06–0.14 nats, and is beaten on both axes by the decoding fix | P6, `P6_RESULT.md`, `P6_ANALYSIS.md` |
| C5 | Nineteen characterized failure modes of automated verification, with the general recipe that fixed them | §7, `CODEBASE_ANALYSIS.md` |
| C6 | A **second, independent project** confirming the failure shapes in a new disguise: a cheap probe too short to see the failure it excluded, a probe fed the wrong token ids, and a gate whose scope did not cover the failure — yielding **a cheap measurement is not a weaker version of an expensive one** | §7.1e, `LESSONS.md` §1.14–1.16 |
| C7 | The same second project's **mechanism hypothesis killed by its own control cell** — the drift direction is several times steeper than random directions of the same length, not flatter — after **six defects** were found by checks rather than by reading: a tied parameter that voided a whole group, a double-counted tensor that put the control itself in the wrong space, a consistency check that compared two different objectives, a sign-flipped central difference that manufactured a 200% "inconsistency" where the two numbers agreed to better than 1%, a reconciliation table that mixed its own objectives, and an artefact that carried a field it never filled | §7.1f, `LESSONS.md` §7 rules 59–69 |
| C8 | A **paradox resolved by reconstruction rather than argument**: the second project's trajectory rises while a single step lowers it. Replaying the trainer's *exact* next batch (its data policy is seeded and deterministic) and recomputing the real step exonerates the **data policy** — the trainer's own step is downhill at every checkpoint — and identifies the momentum-versus-gradient gap as the coupling. Its **first** run failed its own cross-artefact gate because `Optimizer.load_state_dict` aliases the saved state tensors and `opt.step()` mutates them in place, so every arm shared one momentum: **an internal consistency check is not a correctness check** | §7.1f, §7 rules 70–76, `deltakeep/docs/PRETRAIN_DIVERGENCE.md` §3.6 |

---

## 2. Method

### 2.1 Models

| | 44M base | 126M craft | 126M control |
|---|---|---|---|
| unique parameters | 43,724,288 | 125,854,464 | 125,854,464 |
| layers / heads / d_model | 11 / 8 / 512 | 16 / 12 / 768 | 16 / 12 / 768 |
| context | 1024 | 1024 | 1024 |
| initialization | random (seeded) | random (seeded) | random (seeded) |
| tokenizer | 16k BPE, digit-atom split | same (sha256 `26b1f9c6…`) | same |

The registered label `base52m` is retained in filenames and JSON keys for
traceability with earlier runs; amendment A1 to the P5 preregistration records that
the true unique count is 43,724,288 (the tied embedding had been counted twice).
Renaming identifiers retroactively would have broken the provenance chain for no
scientific gain, so the label stays and the correction is documented.

The **control** is a randomly initialized 126M model of identical shape. It exists to
answer one question: *is the read measuring the model, or is it measuring itself?*

### 2.2 Training

| | 44M base | 126M craft |
|---|---|---|
| tokens | 1,474,560,000 | 1,474,560,000 |
| tokens/step | 32,768 | 32,768 |
| optimizer steps | 45,000 | 45,000 |
| peak lr / warmup / floor | 6e-4 / 300 / 6e-5 | 6e-4 / 1,000 / 6e-5 |
| weight decay / z-loss / clip | 0.1 / 1e-4 / 1.0 | 0.1 / 1e-4 / 1.0 |
| seed | 424243 | 424243 |
| hardware | 2× T4 | 2× T4 |
| median throughput | 44,128 tok/s | 20,328 tok/s |
| wall clock | ~100 min + ~7.6 h | 11.01 h + 9.38 h |

The 126M model therefore costs **2.17× the wall time per token** for the same
hardware. Everything that follows is that price being spent deliberately.

### 2.3 Protocol

The protocol is the experimental design, and it is unusual enough to be worth stating
explicitly.

1. **Preregistration before execution.** Each experiment has a `P*_PREREG.json`
   containing its hypotheses, its numeric thresholds, its statistical method, its
   seeds, its cost estimate and — where a decision could be ambiguous — its
   **interpretation table** mapping every outcome to a conclusion. Amendments are
   appended as numbered blocks with a date, a `before_any_arm_was_trained` flag, an
   explicit list of what the amendment does *not* change, and the sha256 of every
   file it touches.
2. **One-shot reads.** A registered read is executed once and reported once.
   Exploratory additions are labelled descriptive and carry no verdict.
3. **Control cells.** Every behavioural claim has a cell that must fail: a
   random-init model, a placebo ablation, or a control arm with the penalty off.
4. **Confidence intervals on every claim.** Wilson intervals for accuracies, paired
   bootstrap (10,000 resamples, seed 987654) for differences, exact McNemar for
   paired binary outcomes.
5. **One code path for the reads.** The mechanistic read ran on CPU float32 and was
   executed to completion twice; both runs produced identical numbers (acc1 0.6551,
   gain +9.503), establishing determinism at the registered seed.

### 2.4 Why not just use an existing model

Because the question in C2 is about what a token budget *buys*. An off-the-shelf model
arrives with an unknown data budget, an unknown curriculum and an unknown number of
epochs over its corpus. Every one of those is a confound for a fixed-token claim. We
control the corpus byte-for-byte (identical tokenizer sha256, identical shard
hashes), the token count exactly, and the seed.

---

## 3. Experiment P4 — capacity at a fixed token budget

### 3.1 Preregistered predictions

| id | prediction | threshold |
|---|---|---|
| V1 | craft validation loss beats base | craft ≤ 3.35 and Δ ≤ −0.15 nats |
| V2 | DDP gives a useful speedup on 2× T4 | ≥ 1.6× and ≤ 22 h projected |
| V3 | checkpoint/resume is continuous | 100-step jump ≤ 0.05 nats |
| V4 | the batch-generation stop set fires | ≤ 1% of 3,200 continuations contain a newline |

### 3.2 Results

| id | measured | verdict |
|---|---|---|
| V1 | craft **3.2787**, base **3.5340**, Δ = **−0.2553** nats | **PASS** |
| V2 | **1.944×**, 21,270 tok/s, 19.3 h projected | **PASS** |
| V3 | registered 100-step jump **+0.0170** nats | **PASS** |
| V4 | **0 / 3,200** newlines (0.000%, Wilson [0.000%, 0.120%]) | **PASS** |

Cost: **20.94 GPU-hours** across six sessions, of which 20.21 h was training, 0.73 h
was probes/read/failures, and 0.17 h was pure waste (a cancelled runaway push). Kaggle
bills wall-clock per session, not per GPU, so 2× T4 costs the same as 1× T4.

### 3.3 The curve is the interesting part

The final loss gap is small. The *shape* of the gap is not.

| tokens | val loss gap (craft − base) |
|---|---|
| 33M (step 1,000) | **−0.0344** (craft worse) |
| 66M | +0.1198 |
| 328M | +0.2091 |
| 819M | +0.2547 |
| 1,475M | **+0.3048** |

The craft model is **below the base at 44 of the 45 common evaluations**; the single
exception is step 1,000. And the gap **widens** with budget — a capacity advantage
still growing at the end of the budget is a model that has not yet spent its capacity.

The one place the craft model leads is instructive. The smoothed train-loss curves
cross at **step 1,200** (39M tokens, 3% of the budget), and from there the craft curve
is below the base at 100% of logged steps. Taken naively, this reads as "the smaller
model learns faster." It is not: the base warms up to its 6e-4 peak by step 300,
while the craft model only reaches 6e-4 at step 1,000. **The crossover lands exactly
when the craft model's learning rate arrives at the base model's.** The first 39M
tokens of the comparison are schedule-confounded and cannot be read as a capacity
finding at all.

> **Finding 1.** At a fixed token budget, 2.88× the parameters buys a small but
> sign-stable loss advantage that is still growing at the end of the budget. The
> apparent early advantage of the *smaller* model is a learning-rate warmup artefact,
> and the curve comparison is only meaningful after the schedules coincide.

---

## 4. Experiment P5 — the induction circuit was already there

### 4.1 What was tested

The canonical mechanistic claim in the literature is that in-context-learning
mechanisms such as the induction head *emerge* at a scale threshold. We tested the
weakest form of that claim, which is also the cheapest: **is the induction circuit
present, and is it stronger, at 43.7M than at 126M after the same 1.47B tokens?**

The probe: a sequence of 64 tokens containing a repeated random block. The first
occurrence is unpredictable (chance floor 1/16384 = 0.000061). The second occurrence
is predictable **iff** the model implements induction. We measure top-1 accuracy on
the second copy (`acc1`) and the log-probability gain over the chance floor.

### 4.2 Preregistered predictions and results

| id | prediction | measured | verdict |
|---|---|---|---|
| C1 | craft copies a random repeat | acc1 **0.6551** [0.6447, 0.6654], gain **+9.50 ± 0.05** nats | **PASS** |
| C2 | craft copies a natural repeat | acc1 **0.8699** [0.8624, 0.8771] | **PASS** |
| C3 | zeroing the top-3 induction heads is causal and specific | gain **−71.1%**, val loss **+2.6%** | **PASS** |
| C4 | the 126M gain exceeds the 44M gain | +9.50 vs +9.38, diff **+0.12** [+0.05, +0.19] | **PASS** |
| C5 | random init scores ~0 | acc1 0.0000 / 0.0001, max excess 0.000 | **PASS** |
| C6 | a placebo ablation does nothing | drop 1.0% vs 71.1% (0.01×) | **PASS** |

### 4.3 The circuit is real and it is causal

The best head in each model is an induction head by the strict test: attention mass on
the position **after** the previous occurrence (`ind` 0.83) and essentially none on
the aligned same-token position (`dup` 0.01).

| model | best head (L,H) | excess | ind | prev | dup | heads with excess ≥ 0.10 |
|---|---|---|---|---|---|---|
| craft 126M | L6H6 | 0.826 | 0.828 | 0.010 | 0.011 | **19** |
| base 44M | L9H0 | **0.848** | 0.852 | 0.011 | 0.015 | **5** |
| control 126M | L3H1 | 0.000 | 0.011 | 0.035 | 0.011 | 0 |

Zeroing the three strongest induction heads costs **71.1%** of the copying while
raising English validation loss by only **2.6%**; zeroing three placebo heads costs
1.0% of the copying and 0.2% of the loss. The effect is causal and specific, and the
random-init control scores the chance floor — the read is not measuring itself.

The same manipulation on the 44M model removes **78.6%** of its copying at a 4.3%
loss cost. **The circuit is causal in the smaller model too.**

### 4.4 The headline is a negative result about emergence

The 43.7M model's best induction head (excess 0.848) is **stronger** than the 126M
model's best (0.826). The interval on C4 excludes zero, so the registered *direction*
holds — but both models sit near the ceiling of log(16384) = 9.70 nats, which
compresses the gain metric. The honest effect size is the **few-percentage-point
accuracy gap** (0.6551 vs 0.6068), not a large behavioural difference.

What the 126M adds is **more induction-capable heads** (19 vs 5 with excess ≥ 0.10),
not a stronger one.

> **Finding 2.** At a 1.47B-token budget, the induction circuit is **not** a threshold
> crossed between 44M and 126M. It is already present and deployed at 43.7M, with a
> *stronger* dominant head. Capacity at this budget buys redundancy and head count,
> not a new mechanism. Any claim of emergence that compares a small model against a
> large one without matching the token budget is measuring the budget.

### 4.5 What P5 does not establish

- **Not a scaling curve.** One seed per model; depth and width differ together.
  "Scale" here means *this pair*, at *this budget*.
- **Not a composition proof.** That a previous-token head feeds an induction head is
  inferred from layer ordering, prev/ind statistics and ablation. No activation
  patching was done.
- **Not a general ICL claim.** Copying a repeat is one probe.
- **Gain is not comparable across families.** The natural-family gain (~3.1 nats) is
  smaller than the random-family gain (~9.5) because English is already predictable
  on the first copy; the accuracy columns are the comparable ones.
- **Head-zeroing measures necessity of the head's *output*, not composition** —
  zeroing removes the output from the residual stream, so a downstream reader of that
  output is hit twice.

---

## 5. Experiment P6a — repetition is an argmax attractor

### 5.1 The observation

Under greedy decoding, both checkpoints collapse into repeated text. The 126M craft
model's Roman Empire completion repeats a three-sentence unit that the sentence
splitter breaks at "A.D." — so a **sentence-level** loop detector calls it "not
looped" while the longest repeated phrase averages **37 words**.

### 5.2 The measurement

13 decoders × 20 registered prompts × 150 tokens, on both checkpoints. **0 GPU-hours** —
this is a decoding-time measurement on existing checkpoints. `copy8` (share of
generated word 8-grams that repeat) is the primary metric, chosen after a metric audit
(`scripts/metric_audit.py`) showed that the sentence-level metric under-detects a
phrase-level failure.

| decoder | loops (sentence) | sent_share | copy4 | **copy8** | distinct-2 |
|---|---|---|---|---|---|
| greedy | 30.0% | 0.428 | 0.707 | **0.660** | 0.249 |
| temp 0.8 + top-k 50 | 0.0% | 0.161 | 0.032 | **0.002** | 0.892 |
| temp 1.0 | 0.0% | 0.172 | 0.001 | **0.000** | 0.985 |
| top-p 0.9, temp 1.0 | 0.0% | 0.189 | 0.014 | **0.002** | 0.943 |
| no-repeat-8gram + greedy | 0.0% | 0.162 | 0.306 | **0.064** | 0.488 |
| sentence-level loop breaker | 30.0% | 0.428 | 0.707 | **0.660** | 0.249 |

The base 44M behaves identically (greedy 35% loops, copy4 0.747; every sampling
decoder 0–5% loops, copy8 0.000–0.143).

Two details worth keeping:

* The **sentence-level loop breaker never fires** — its output is byte-identical to
  plain greedy on every prompt (all deltas exactly 0.000). It looks like it works
  because the loop flag is unchanged; it works because it does nothing.
* `no_repeat_8gram` is the **only deterministic** intervention that moves the needle,
  and it is a *partial* fix: copy8 0.660 → 0.064, longest repeated phrase 37 → 9
  words, but 16 of 20 completions still contain a repeated *word* 8-gram, because the
  ban operates on token 8-grams while the metric counts word 8-grams.

### 5.3 Why the fix belongs at decoding time

P5 established that the copying mechanism is **causal** and **specific**: zeroing the
top-3 induction heads removes 71% of the copying for 2.6% of validation loss. A
training-side penalty saying "do not copy a repeated context" suppresses exactly that
circuit — the circuit that makes the model able to copy *at all*.

The mechanism was measured directly on the model's own output. Inside the model's own
greedy completions there were 2,893 copy positions; the target token held
p(target) mean 0.883 / median 0.953 / p90 0.997, against a runner-up mean 0.037 /
median 0.017, and the copy was the argmax at **100.0%** of those positions. In the
model's *training* text, a repeated 8-gram appears in only 1.59% of positions. So
the model is not trained to avoid copying — it is trained to copy at a rate 55× lower
than the rate at which greedy decoding makes it copy.

The exact local flip was simulated: with a penalty of λ = 4, the argmax would flip at
99.1% of loop positions; λ = 16, 79.8%; λ = 64, 47.6%; λ = 100, 36.5%; λ = 256,
22.7%. **A penalty strong enough to move the argmax at a majority of positions costs
more copying capability than it is worth at this scale.**

> **Finding 3.** Degenerate repetition under greedy decoding is an **argmax attractor**,
> not a corrupted representation. It is eliminated at decoding time at zero training
> cost (temperature 1.0 + top-k 50, or top-p 0.9), and the training-side fix that is
> commonly proposed is predicted to damage the copying circuit that P5 showed is
> causal for in-context copying.

### 5.4 P6: the training-side counterfactual — preregistered, run, and closed

Because the preceding measurements make a *prediction* about what a training-side
penalty will do, and because the decision of whether to run it should not be made
after seeing its result, the experiment was fully preregistered before any arm was
trained (`P6_PREREG.json`, amendments A1–A10; A5–A10 are **packaging-only** — no
threshold, metric, prompt, seed, penalty, schedule, arm or interpretation rule was
changed by any of them, and all ten carry `before_any_arm_was_trained: true`).

Four arms from the same craft checkpoint, same data windows in the same order, same
schedule (2,000 steps, lr 6e-5, warmup 50, batch 8 × accum 2), only the penalty
differs:

| arm | λ | k | role |
|---|---|---|---|
| A0 | 0 | 8 | control — identical code path, penalty off |
| A1 | 16 | 8 | **primary** |
| A2 | 64 | 8 | high dose |
| A3 | 64 | 16 | surgical at the detection threshold |

The **λ ladder was amended before any arm was trained** (A1: primary λ fixed at 16;
A4: A2's λ raised from 4 to 64, A3's k raised from 16 to 64) so that the arms span
the measured local-flip curve rather than clustering where it is saturated.

Registered gates (unchanged since filing):

| gate | criterion | measured | verdict |
|---|---|---|---|
| G0 | trainer selftest passes; copy-position rate within factor 2 of 1.59%; ≥ 2,000 steps/arm | selftest PASS ×4; rate 0.0063; **A0 ran 1,452 steps** | **FAIL** (§5.4.1) |
| G1 | copy8(A1) − copy8(A0): paired-bootstrap CI upper < 0 and point ≤ −0.20 | **−0.746 [−0.811, −0.680]**, McNemar p = 0.0010 | **PASS** |
| G2 | val loss(A1) ≤ val loss(A0) + 0.05 nats | 3.3362 vs 3.2754 = **+0.0608** | **FAIL** |
| G3 | P5 thresholds preserved: acc1 ≥ 0.50, gain ≥ 4.0, top-3 ablation gain drop ≥ 40% | acc1 **0.040**, gain 2.83, drop **−5.97%** | **FAIL** |
| G4 | A0 reproduces the craft baseline: \|Δcopy8\| ≤ 0.05, \|Δloop\| ≤ 5 pts, \|Δval\| ≤ 0.02 | copy8 0.041 ✓, val 0.0033 ✓, **loop 20.0 pts ✗** | **FAIL** |
| G5 | p(target) at k = 8 ≤ 0.50 | **0.0138** (craft 0.836, A0 0.836) | **PASS** |

Registered interpretation table (fixed in advance for all four outcomes):

| | G3 passes | G3 fails |
|---|---|---|
| **G1 passes** | training route viable | loop and copy are one circuit → use decoding |
| **G1 fails** | attractor not moved → use decoding | dead end at this budget |

**The result lands in the top-right cell: G1 PASS / G3 FAIL.** The penalty breaks the
loop and destroys the circuit that makes the copying possible. The registered
verdict was:

> **The loop and the copy are the same circuit at this scale: you can have one without
> the other. The decoding fix is the answer.** The training-side route would need a
> different mechanism — exposure to the model's own generations, or a decode-time
> intervention on the circuit itself — and this experiment says **not to try more
> lambda/k values**.

> #### ⚠ This verdict is WITHDRAWN (2026-11-29, after P7)
>
> The first sentence of that quote — *"the loop and the copy are the same circuit"* —
> **is not supported.** P7 took the decode-time route this verdict itself named, and
> found that removing the circuit does **not** break the loop (§5.5). The second
> sentence — *"the decoding fix is the answer"* — **stands, and is reinforced**: the
> decode-time circuit intervention reaches copy8 −0.193, while the trivial decoder
> fix reaches −0.742.
>
> What survives from this section is every **measurement**: the penalty did break the
> loop; it did destroy the circuit; it did cost quality; the smallest dose did beat
> the larger ones. What does not survive is the **causal inference** that joined two
> well-measured facts into a third claim neither could carry.

Both halves of that verdict are measured, not inferred:

- **The dose ladder confirms the last clause.** A1 (λ = 16) has the *lowest* copy8
  (0.040 vs 0.085 and 0.119) *and* the *lowest* val loss (3.3362 vs 3.3625 and
  3.4486). Quadrupling λ made both worse; so did moving the mask to k = 16. More
  penalty does not buy more loop suppression — it buys more damage.
- **The mechanism check confirms the first clause.** G5 passes: the penalty moved
  the model's probability of the copied token from 0.836 to **0.0138**. And the
  control certifies that it fired in the right place: A0's copy-position sequence is
  a **byte-identical prefix** of A1's and A2's (all 58 logged steps), so the control
  and the treatment saw exactly the same positions, in the same order, on the same
  data.

#### 5.4.1 G0 failed, and neither cause was the intervention

G0 failed on two clauses at once, and they have to be separated before the other
gates can be read.

**Cause A (real): the control was truncated by the wall-clock guard.** The kernel
launched the arms in the registered order A0 → A1 → A2 → A3, every arm with
`--max_minutes 95`. A0 ran **first**, paid the session's cold-cache cost for the
4 GB corpus (**4,524 tok/s** at step 25, against 17,334 / 17,432 / 17,549 for the
three arms that followed), and hit the 95-minute guard at step **1,452 of 2,000**.
The treatment arms ran in 54–64 minutes each with the corpus already cached.

**Cause B (a reference-precision artefact): the band is narrower than the error of
the measurement it is built on.** The registered reference — "the offline
prevalence", 1.59% — came from a **48-window** measurement. Measured over **1,000
windows** on the real corpus the true k = 8 rate is **0.619%** (SE 0.00008); the
48-window estimator's own bootstrap 95% CI is **[0.262%, 1.243%]**, and the
probability that a 48-window run produces a value at least as large as the
reference is **0.003** — a one-in-333 tail draw. The band [0.795%, 3.18%] built
around that tail draw therefore *excludes the truth*. All four arms are
statistically consistent with the true rate (A0 0.00664 [0.00518, 0.00734], A1
0.00630 [0.00533, 0.00717], A2 0.00630 [0.00534, 0.00715], A3 0.00132 [0.00121,
0.00222] for k = 16), and the trainer's and the prevalence script's two
implementations of the mask agree to a factor of **1.001**.

> **A reference that is a small-sample point estimate can be noisier than the band
> built around it.** When a gate fails, measure the *yardstick's* precision before
> concluding that the *treatment* was wrong. Here the run was "invalidated" by the
> error in the reference, not by anything about the penalty.

#### 5.4.2 The bias directions, stated

- **G1 is safe.** The step-count confound runs *against* the treatment: 1,452 steps
  of the same natural text moved copy8 from craft's 0.746 to **0.786** — nominally
  *up*. Natural-text training does not reduce self-copying; that is why P6 exists.
  The effect (−0.746 copy8, −55 loop-rate points) is ~18× the entire drift G4
  detected, so even the maximum possible distortion leaves it standing.
- **G2's failure is conservative.** A0 was cut off while still improving, so its
  val loss is an *overestimate* and the registered +0.061 nats is a *lower bound*.
  At **matched steps** (same evaluator, same data, same seed) the penalty costs
  **+0.135 nats at step 1,000** and +0.162 at step 500 — 2.7–3.2× the materiality
  threshold, not 1.2×. A truncated control makes a quality gate read the wrong way.
- **G3's failure is not a step artefact.** The control, with **548 fewer steps**
  than the treatment, has a fully working circuit (acc1 0.6736, causal ablation
  drop 69.49%). It was destroyed by the **penalty**. In A1 the top-3-head ablation
  gain (2.9939) is *larger* than the un-ablated gain (2.8254) and indistinguishable
  from the placebo (2.8447): no head is left that carries the effect.
- **G4's failure voids exactly one claim and it is the tempting one.** The control
  drifted toward *more* looping (55.0% vs craft's 35.0%), so A1's advantage is
  **overstated** — and by G4's own registered wording, **no claim of the form "A1 is
  better than the craft checkpoint" may be made.** That claim was never needed; the
  registered verdict is about A1 vs A0.

#### 5.4.3 The practical comparison

| | decoding fix (P6a) | training-side fix (P6 A1) |
|---|---|---|
| copy8 | **0.000** (temp 1.0) / 0.002 (temp 0.8 + top-k 50) | 0.040 |
| loop rate | **0.0%** | 0.0% |
| distinct-2 | **0.985** / 0.892 | 0.593 |
| quality cost | **zero** (weights untouched) | +0.061 nats registered, +0.135 at matched steps |
| induction circuit | **intact** (acc1 0.655, causal drop 71.1%) | **destroyed** (acc1 0.040, drop −6.0%) |

The protocols differ (max_new 150 vs 200), so the two copy8 columns are not
strictly comparable — but the ordering is not close enough for that to matter. **The
training-side penalty bought a worse self-copy rate than a temperature, and paid for
it with a destroyed circuit and a measurable loss of quality.**

**Status: CLOSED.** Full machine half: `P6_RESULT.md` (generated by the pinned
`scripts/p6_report.py`). Full honest reading, with the diagnosis, the bias
directions and the explicit list of what the run cannot support: `P6_ANALYSIS.md`.
The next registered experiment is **P7**: exposure to the model's own generations,
which must be preregistered before any arm runs and must not inherit either of the
two failure modes above.

> **Both P6 documents now carry the P7 withdrawal banner.** They state P6's
> central verdict verbatim, and P7 withdrew that verdict's causal inference.
> Leaving them unmarked would mean that the record which *survives* is not the
> record that was corrected — a reader opening either file alone would read a
> claim the project has withdrawn. So each file carries a visible banner at the
> top and a marker at the point of the claim, and **nothing else is changed**:
> `scripts/p6_withdrawal_banner.py --check` verifies that `P6_RESULT.md`'s body
> is still **byte-identical** to what the pinned `scripts/p6_report.py`
> produces today, and that `P6_ANALYSIS.md`'s body still matches its blessed
> hash. The banner's numbers are read from the P7 artefacts, not typed in, so
> the correction cannot drift away from the evidence.

---

## 5.5 Experiment P7 — the direct test, and a public correction

> ### ⚠ CORRECTION (added 2026-11-29, after P7)
>
> **§5.4's registered verdict — "the loop and the copy are the same circuit at this
> scale" — is NOT supported and is withdrawn.** P7 tested it directly and it failed.
> The corrected statement is in §5.5.4. Everything else in §5.4 (the penalty's
> measured effects, the G0 diagnosis, the dose ladder, the decoding fix) stands.

### 5.5.1 What P7 asked, and why it could not be argued with

P6's verdict rested on **two inferences stacked on top of each other**: (1) a
training-side penalty broke the generation-time loop, *and* (2) the same penalty
destroyed the P5 induction circuit. A sceptic could always say the penalty broke
the loop for some other reason — it acted on every duplicate context, not just the
induction circuit — and that the circuit died as a side effect of a general
degradation.

P7 removes the confound by doing the one thing that isolates the circuit: it
**removes the induction heads from a model that was never trained**, at decode
time only. No penalty. No gradient. No weight change. The only difference
between two arms is *which attention rows are zeroed*. **0 GPU-hours.**

The preregistration (`P7_PREREG.json`, public on GitHub before any arm produced a
completion) fixed 11 arms, five gates and a complete interpretation table,
including the rule that a G1 failure with a healthy control is a statement about
the circuit, not a broken experiment. Two implementation bugs were found and
fixed before the result was read (§7.1c); the second one is the most
interesting failure in this paper.

Three more faults were found **after** the result was read, while rendering it
(§7.1d). None of them changed a measurement: they were a reader that could not
read its own log, a log that had quietly gone stale, and a selftest that was
still testing a look-alike rather than the runner. The correct statement of
what happened is therefore: **the science was sound and the record-keeping was
not, and the record-keeping is what the last two sections are about.**

### 5.5.2 The result

The control C0 reproduced P6's published craft baseline **byte-for-byte on all 20
prompts**, so the numerical-path difference between the intervention's explicit
attention and the model's own SDPA path is exactly **zero** for this checkpoint.

| arm | what it is | loop | copy8 | Δ copy8 vs C0 | 95% CI | prompts worse | identical to C0 |
|---|---|---|---|---|---|---|---|
| **C0** | control (explicit path, no ablation) | 35.0% | 0.746 | — | — | — | — |
| **C1b** | **PRIMARY — unconditional top-3** | **60.0%** | 0.707 | **−0.039** | **[−0.176, +0.092]** | **9/20** | 1/20 |
| C1a | unconditional top-1 | 40.0% | 0.664 | −0.082 | [−0.179, +0.012] | 6/20 | 1/20 |
| C1c | unconditional top-8 | 50.0% | 0.553 | −0.193 | [−0.337, −0.048] | 4/20 | 1/20 |
| C2a | conditional top-1 (k=8 trigger) | 40.0% | 0.717 | −0.029 | [−0.053, −0.007] | 2/20 | 9/20 |
| C2b | conditional top-3 | 35.0% | 0.701 | −0.045 | [−0.074, −0.020] | 1/20 | 8/20 |
| **C2c** | **conditional top-8** | **30.0%** | 0.553 | **−0.193** | **[−0.285, −0.113]** | **0/20** | 3/20 |
| C3a | placebo, 1 random head | 40.0% | 0.702 | −0.044 | [−0.100, +0.001] | 4/20 | 6/20 |
| **C3b** | **placebo, 3 random heads (P5's own placebo)** | 50.0% | 0.689 | **−0.057** | **[−0.118, +0.013]** | 4/20 | 2/20 |
| C3c | placebo, 8 random heads | 55.0% | 0.730 | −0.015 | [−0.127, +0.088] | 9/20 | 1/20 |
| **R1** | **registered reference: `no_repeat_4gram`** | **0.0%** | **0.004** | **−0.742** | **[−0.806, −0.671]** | **0/20** | 0/20 |

The gates, exactly as they were registered:

| gate | what it asks | result |
|---|---|---|
| **G0** | implementation validity | **PASS** — selftest **32/32** (and the renderer's own selftest, 16/16, proves this gate *can* fail); the log carries a **staleness marker** — the sha256 of every file the selftest exercised — so a log that predates a code change fails G0 instead of certifying it; the control is byte-identical to P6's published SDPA baseline on 20/20 prompts |
| **G1** | PRIMARY: does the unconditional top-3 ablation break the loop? | **FAIL** — Δ copy8 −0.039, CI [−0.176, +0.092] (direction unresolved) and |Δ| < the 0.20 materiality threshold; the loop rate went **up**, 35% → 60% |
| **G2** | specificity: does a random 3-head ablation do the same? | **PASS** — the placebo's CI [−0.118, +0.013] includes 0 |
| **G3** | was the circuit actually removed? | **PASS** — the top-3 set removes the induction gain; the placebo removes almost none |
| **G4** | does the conditional arm do collateral damage? | **PASS** — identical to the control, token for token, up to the first trigger step on **20/20** prompts for all three conditional arms |
| **G5** | did the mechanism fire on the model's distribution? | **PASS** — the model's mean probability of the true token at the k = 8 copy positions of natural text fell **0.836 → 0.427** (the greedy-is-copy rate 0.942 → 0.628); the registered threshold is ≤ 0.50 |

**Registered interpretation (`G1 FAIL / G3 PASS / G2 PASS`): P6's central claim
is wrong and must be corrected in public.**

Note what G5 adds, because it is what makes this a *clean* falsification and not
a shrug. The intervention **did** take effect on the model's distribution: the
probability the model assigns to the copied token at the k = 8 copy positions of
natural text fell from **0.836 to 0.427**, and the rate at which the copied token
was the greedy choice fell from **0.942 to 0.628**. The circuit was gone
(71.1% of the induction gain, against 1.0% for the placebo). **So this is not
"the intervention was too weak" — the intervention did exactly what it was
designed to do, and the loop survived it.** That is the difference between a
null result about a mechanism and a null result about the hypothesis.

### 5.5.3 What actually happened — and it is more interesting than the verdict

Look at the two rows that matter most, and at what the completions did.

The unconditional top-3 ablation **removed the induction circuit** (G3) and the
**placebo did not** (G2) — and the loop **did not break**. Worse, the *sentence-level
loop rate rose from 35% to 60%*. The effect is not small-and-inconclusive; it is a
**high-variance reshuffle**: 10 prompts got better, 9 got worse, 1 was
unchanged, and the per-prompt Δ copy8 ranges from **−0.720 to +0.445**.

Two completions show what is actually going on.

> **Prompt 15 — the ablation HELPED:**
> - control: *"tiny pieces of DNA can make up a protein called an enzyme called an enzyme called an enzyme…"*
> - ablated: *"tiny pieces of DNA can be transferred from cell to cell, allowing scientists to study how cells respond to stress and how cells respond to stress."*
>
> **Prompt 18 — the ablation CREATED a loop:**
> - control: *"The team was able to get back into the game by scoring five goals and scoring five assists."*
> - ablated: *"And I feel like I need to get back into my routine. And I feel like I need to get back into my routine. And I feel like I need to get back into my routine."*

**The repetition is not carried by the induction circuit. It is a generic argmax
attractor**, and the induction circuit is one of the routes into it. Removing the
route does not remove the attractor; it changes which attractor the trajectory
falls into, sometimes luckily and sometimes not.

That is why the **conditional** arms behave so differently, and why the most
interesting arm is not the primary one:

- The k=8 trigger is **eager** — it first fires at step 19–80 on the 20 prompts —
  but it fires on the model's *own* output, so the intervention is only ever
  active on a trajectory that has **already started repeating**.
- **C2c** (conditional top-8) has the largest resolved effect of any circuit
  arm, **Δ copy8 −0.193 [−0.285, −0.113]**, the loop rate **falls** 35% → 30%,
  and — the part that makes it usable — **it made 0 of 20 prompts worse.**
- **C2c is still 3.8× worse than the trivial reference.** R1 (`no_repeat_4gram`,
  four lines of decoder logic) gets **−0.742 [−0.806, −0.671]** and a **0.0%**
  loop rate.

So the circuit intervention is **real but small, and it is not competitive with
the decoding fix.** Its value is not that it beats a temperature; it is that it
is a *surgical*, deterministic, quality-preserving nudge that **never made a
completion worse** — the property a temperature does not have, because a
temperature can and does produce factually empty text.

### 5.5.4 The corrected statement

**Withdrawn (P6 §5.4):** *"The loop and the copy are the same circuit at this
scale."*

**Corrected (P7):** *The induction circuit is **not** what makes the generation
loop. Removing it — directly, at decode time, with the circuit demonstrably
gone — does not break the loop and often makes it worse. The loop is a generic
argmax attractor that a circuit ablation cannot reach; the induction circuit is
one way into it, not the mechanism of it.*

**What survives from P6:** every *measurement*. The penalty did break the loop;
it did destroy the induction circuit; it did cost 0.06–0.14 nats; the smallest
dose did beat the larger ones; and the decoding fix still beats the training-side
fix on both axes. **What does not survive is the causal claim that joined the two
facts together.** P6's own registered verdict named the two ways out —
"exposure to the model's own generations, or a decode-time intervention on the
circuit itself" — and P7 took the second. It is the second route that produced
the correction.

**What this says about P6's method, fairly:** P6 was not careless. It had a
placebo, a dose ladder, a control that certified the treatment fired in the
right place, and a gate that specifically looked for the circuit's destruction.
What it lacked was a way to **falsify** the joint claim, and the joint claim is
what it actually concluded. Two well-measured facts were made to carry a third
inference that neither of them could carry. P7 is that third measurement.

### 5.5.5 What P7 does not establish

- **One checkpoint, one prompt set, one seed.** Every statement is about this
  126M model at 1.47B tokens under greedy decoding.
- **The ablation is a blunt instrument.** Zeroing 3 of 192 attention heads'
  rows damages the model in ways the circuit read does not measure. G5's copy-
  pressure read exists precisely to separate "the circuit is gone" from "the
  model's copying behaviour is gone", and it is reported in `P7_RESULT.md`.
- **C2c's −0.193 is a real effect at n=20 but a small one**, and its CI
  [−0.285, −0.113] excludes zero only because the intervention is *consistent*,
  not because it is large.
- **The trigger's eagerness limits the surgical arms.** The k=8 token trigger
  fires early on almost every completion, including ones that do not loop at the
  sentence level, so the conditional arms are "less bad" rather than "on demand".

---

## 6. Threats to validity

**One seed per model.** Every cross-model claim in this paper is a statement about
these two runs, not a population claim. There are no error bars over seeds.

**Depth and width vary together.** The 126M is deeper *and* wider. "Capacity" is not
isolated to one dimension.

**Warmup lengths differ** (300 vs 1,000 steps), so the first ~2% of the budget is
not a like-for-like comparison. Section 3.3 identifies the confound and excludes the
affected region from the capacity claim.

**Loop rates depend on the protocol.** 10/20 at 200 tokens under P4's criterion,
7/20 with the 0.5 sentence-share criterion at 200 tokens, 6/20 at 150 tokens. Any
quoted rate must state its protocol. `copy8` is the protocol-stable metric, which is
why it is P6's primary.

**No quality metric is claimed for the decoder sweep.** A model scores its own text
well precisely when the text is repetitive, so loss under the generator is not a judge
here. Every completion of every strategy is published for eyeballing.

**Sampling raises factual-nonsense risk, not just repetition risk.** The 126M model
is small; at temperature 1.0 it produces fluent-looking but frequently factually
empty text. For a research instrument that is the right trade. For factual use,
temperature 0.8 with top-k 50 is the safer default — it still drives loops to 0% and
copy8 to 0.002.

**Two checkpoints.** The decoder conclusion is measured on the 44M base and the 126M
craft model. It has not been tested on a larger model and there is no reason to
expect it to change.

**P6's control was truncated, so A1-vs-A0 is not a step-matched comparison.** The
control ran 1,452 of the registered 2,000 steps because it was the first arm in the
session and hit a wall-clock guard (§5.4.1). Every A1-vs-A0 statement in this paper
is therefore read against a *truncated* control. The bias directions are stated
explicitly in §5.4.2 and they are conservative for the conclusion that was drawn,
but they are real: we cannot say what a completed A0 would have done. Re-training
A0 is **not permitted** by the registered stopping rule — "no arm is re-trained with
different hyperparameters after a result exists; a second run would be a new
registered experiment with its own amendment."

**P6's G0 band was built on a 48-sample reference.** The gate compares a measured
copy-position rate against a point estimate whose own 95% interval is wider than the
band around it (§5.4.1). The gate failed for a reason that has nothing to do with
the intervention. We report this rather than re-deriving a corrected band, because
re-deriving a band after seeing the result is exactly the move the preregistration
exists to prevent. The measurement that the *next* experiment must make differently
is stated in `P6_ANALYSIS.md` §9.

**P6 is one corpus, one model, one budget, one mask family.** 4.0 GB of tokens, a
126M model, 2,000 steps at 32,768 tokens/step, and a k ∈ {8, 16} unlikelihood mask.
Nothing here transfers automatically to a different architecture, a longer budget or
a larger model — including the finding, now **withdrawn**, that the loop and the copy
are the same circuit, which was a claim about *this* model at *this* scale.

**P7 is one checkpoint, one prompt set, one seed.** Every statement in §5.5 is about
this 126M model at 1.47B tokens under greedy decoding. The correction it forces is a
correction *of this paper's claim about this model*, not a general claim about
induction heads.

**A circuit ablation is a blunt instrument.** Zeroing 3 of 192 attention heads'
rows damages the model in ways the circuit read does not measure. G5's copy-pressure
read exists to separate "the induction circuit is gone" from "the model's copying
behaviour is gone", and it is reported in `P7_RESULT.md`.

**The methodological claims are stronger than the experimental ones, and that
asymmetry is deliberate.** §7 and §7.1e's findings are *procedural* — about
what a gate, a probe or a diagnostic is allowed to certify — and they are
supported by the artefacts in this repository. They are **not** claims about
language models, and they should not be read as such. In particular, the
second project's divergence (§7.1e) is an **open mechanism** in *that* project:
the unbounded-state hypothesis was measured and falsified, the optimiser's
step size was measured and ruled out, the corpus was measured and exonerated,
the geometry is the live hypothesis, and the **data policy** was exonerated by
replaying the trainer's exact next step — but the mechanism is **not
established**, and this paper does not claim it is. What the second project
contributes here is a *negative* result and three *procedural* lessons, and
that is all it contributes.

**§7.1f's contribution is also procedural, and it is narrower than it looks.**
The control cell killed a hypothesis about the second project's drift; it did
**not** establish the mechanism behind that drift. What it establishes is a
statement about *measurement*: a mechanism hypothesis needs a control cell, and
a control cell is only as good as the measurement it controls. The three
defects it required were found in **one** probe, in **one** model, with **one**
kind of aliasing (a tied parameter). The general form of the rule — *a zero in
a decomposition probe is more often a broken probe than an inert group* — is
supported by **one** instance here and by the seventeen other failure modes in
§7, and its **completeness** should not be read as established.

**A procedural finding is only as general as the diversity of the cases that
produced it.** Every failure mode catalogued in §7 was found by *looking for
it* in one project, with one team's habits and one set of tools. §7.1e is a
second project, with a different architecture, a different corpus and a
different failure, and it is the reason we believe the shapes generalize — but
two projects is two, not a survey. A reader should treat the *catalogue* as
reliable and the *completeness* of the catalogue as unreliable.

---

## 7. The methodological finding: gates that lie

This section is not a postscript. On a free tier, with no bill to tell you that
something broke silently, **the verification infrastructure is the experiment**.

Nineteen failure modes were characterized, each of which shared one shape:

> **A gate that reports success while the thing it guards is wrong is worse than no
> gate.** It converts an unknown failure into a confident wrong answer, and it does so
> at exactly the moment the reader stops looking.

The two most recent are different in *direction* and are labelled as such:
failure 17 was a **diagnostic** that reported the intent rather than the
behaviour (a false positive — it certified a wrong arm), and failure 18 was a
**reader** that could not read its own log (a false negative — it refused to
certify a correct one). The second is the safer direction to fail in, and it
still cost a published verdict until it was found.

| # | The gate | What it actually did | How it was found |
|---|---|---|---|
| 1 | digit-atom check | flagged *non-digits* — inverted, so it failed correct builds | read the failing build's log |
| 2 | upload check | returned `rc 0` while uploading nothing | compared the on-Kaggle size to the staged size |
| 3 | corpus gate C1–C9 | read `meta.json`; the corpus has `meta-<source>.json`, so it **returned before running any gate** | looked for the gate's own output |
| 4 | leak detector | searched the **last 128 KB** of the eval shard as one contiguous run — a *scattered* leak is invisible to it | byte-level probing of the real shard |
| 5 | dataset creation | `datasets create` on an existing slug returns rc=0 and **does nothing** | found the old data still there |
| 6 | runner's kernel check | verified only the states it liked; a kernel in ERROR with a stale dataset was neither verified nor re-pushed | read the stuck `3/6` state |
| 7 | checkpoint upload | logged `rc 0` and changed nothing | byte comparison |
| 8 | manifest `leak_found: false` | written by a detector **not capable** of producing it | measured 3/40 windows leaking while the manifest said clean |
| 9 | P6 push gate | passed a notebook whose embedded modules **could not be imported** | AST import-closure scan + runtime import |
| 10 | corpus dataset slug | named `lm44m-pretrain-data`, which is a **NOTEBOOK**, not a dataset | the mount came up empty; 2 × 3 GB spent before the root cause |
| 11 | corpus layout assumption | verified the dataset's **bytes** and then assumed a directory layout Kaggle does not produce — `--dir-mode zip` **flattens** the staging folder | the remote file list, read |
| 12 | mount discovery | the fallback guard was a **tautology**: `(p.parent / 'pretrain_data').name != 'pretrain_data'` is false for *every* parent, because `.name` is the last component of a path *construction*, not an existence check | the kernel died on `assert tok_hits` in 21 s, 0.01 GPU-h |
| 13 | kernel slug declaration | declared `id: …/p6-ul`; Kaggle **derives the slug from the title** and silently ignored the id, creating `…/p6-anti-repetition-penalty` | one line of push output; `kernels status` on the declared slug |
| 14 | upload log printer | printed `out.strip()[-800:]` — the **last** 800 chars, which for a real upload is all progress bar, so the line saying *"creation error"* was never shown | re-read the captured output with the bar reproduced in full |
| 15 | G0's copy-position reference | compared a measurement against a **48-window point estimate** whose own 95% CI is wider than the band built around it, so the band excluded the truth | bootstrapped the reference estimator itself: P(a 48-window run gives ≥ the reference) = 0.003 |
| 16 | the wall-clock guard as a stopping rule | truncated **whichever arm ran first** — and the arm that ran first was the **control** | the launch order in the session log plus the first-step throughput (4,524 vs 17,334 tok/s) |
| 17 | P7's `n_ablated_steps` **diagnostic** | counted the *intended* `use` flag, not what the attention layer actually did — so the conditional arm reported "ablated at the 125 trigger steps" while the model was in fact ablated at **all 200** | the cross-check: the buggy conditional arm's numbers were arithmetically identical to the unconditional arm's, so the fix predicted that the re-run unconditional arm must reproduce the discarded one exactly |
| 18 | P7's **gate G0 reader** | the renderer could not read its own log (UTF-16 vs UTF-8), so a selftest that had **passed 29/29** was reported as "no data"; and the log was **stale** relative to the code it was supposed to certify | asking why a passing selftest had no data — the one question that found all three faults at once |
| 19 | the **Kaggle CLI's own authentication check** | declared a **live** token invalid — *"Ignoring invalid/expired access token"* — because the introspect response omits the `active` field and the client's type **defaults it to `False`**; every command then printed *"Authentication required"* | one control call to a **sibling endpoint** with the **same token and the same headers** returned HTTP 200 |

Failures 10–14 are one shape repeated five times: **Kaggle has two namespaces (dataset
and notebook), a title is a namespace key, a slug is a namespace key, and an upload
verdict is a line of prose that the exit code does not carry.** Three of them cost real
money of the only currency this project has — GPU hours and 6 GB of upload bandwidth.

Failures 15–16 are one shape repeated twice, and it is a shape the earlier fourteen
could not have produced, because they only appear once an experiment is *read*:
**a measurement whose yardstick was never itself measured.** A reference is not a
constant. It is an estimate, with a sample size and an error bar, and if the bar
around it is narrower than the reference's own error then the comparison is not a
comparison — it is a coin toss with extra steps. The second one is a *design* error
of the same family: **arm order is a confound, and the cheapest arm to make
confounded is the control**, because the control is the one that runs first and
pays the cold-cache cost.

And the one that mattered most, because it survived three fixes:

**The instructions corpus really leaked.** The first reading — "the same pair appears
4–8 times" — was *wrong*: all 49,178 pairs are unique. The true cause is that **the
same task appears in two source datasets**, one of which appends a `\nPLAINFORMAT`
suffix to its prompts and one of which does not, so the two copies differ by that
suffix while sharing a long contiguous answer body (up to 503 windows of 256 tokens).
The existing 64-gram near-duplicate guard could not see it because it samples gram
starts on a **fixed-offset grid** — two copies of the same content at different
offsets land on different phase grids and share almost no grams.

Four attempts were written. Each was plausible. Each was measured. **Three still
leaked.**

| fix | measured result |
|---|---|
| order-independent gram guard | caught 2 of 3 known leaks; one survived |
| exact-pair dedup | does nothing — all pairs already unique |
| group by the **exact** prompt text | still 3 of 40 eval windows leaked |
| group by a **NORMALISED** prompt key + a normalised completion-prefix key | **0 leaks**, exhaustively |

The working fix was validated on the real 49,178-pair file with an **exhaustive**
window index (every eval window against every train window, exact, no sampling)
before it was committed, at a cost of ~1% of the eval shard.

### 7.1 The recipe

1. **Check the artefact, not the report.** Not the manifest, not the metadata field,
   not the exit code — the bytes. Does the uploaded file have the staged size? Does
   the eval window appear inside the train blob? Does the notebook's embedded set
   import?
2. **Prove the fix against the real artefact, exhaustively.** A fix validated on a
   sample is a hypothesis. The working leak fix was validated on every window.
3. **Give every gate a negative control.** A gate that has never been observed to
   fail is not known to work. The P6 push gate has an **eight-case** selftest that
   deliberately drops three modules, tampers with one byte, changes an arm, declares
   a notebook slug as a dataset, and declares an id that does not match the title.
4. **Make staleness detectable.** The corpus manifest now records
   `leak_probe_windows`; the pipeline rejects any manifest with fewer than 20 probes.
   A dataset built by the weak detector can no longer pass verification, so the fix
   reaches production without anyone having to remember to rebuild.
5. **A tautology is not a guard.** `(p.parent / 'x').name != 'x'` is false for every
   possible parent, so the branch it guards can never be taken. The compiler accepts
   it, the runtime accepts it, and the failure arrives as an unrelated assertion on a
   remote machine. Check that the condition you wrote can ever be *true*.
6. **Prove the cheap thing before the expensive thing.** Two 3 GB uploads and a
   20-minute polling loop were spent because a 1-byte dataset would have answered the
   namespace question in two seconds.
7. **Two traps that will waste your time if you do not know them.** A Kaggle dataset
   *title* must be unique across datasets **and notebooks** — the first P6 corpus
   upload uploaded 3 GB successfully and *then* had its creation rejected. And a
   truncated pipe turns a success into `rc=1`, because the CLI dies on a broken pipe;
   never trust an exit code that came from `… | Select-Object -First N`.
8. **Measure the yardstick before you blame the treatment.** A reference is an
   estimate, not a constant. Every reference used in a gate must report the number of
   samples it came from **and its own confidence interval**, and the band around it
   must be at least as wide as that interval. When a gate fails, the first question
   is not "did the intervention fail?" but "would this gate fail on a correct
   intervention?" — and the way to answer that is to bootstrap the reference's own
   estimator. In P6 the band [0.795%, 3.18%] was built around a 48-window estimate
   of 1.59% whose own 95% CI was [0.262%, 1.243%]; the true rate was 0.619%, and
   the band excluded it. The gate failed; the intervention was fine.
9. **Order your arms so the control is not the one that pays.** The first arm in a
   session pays the cold-cache cost for the corpus — in P6 the control ran at
   4,524 tok/s against 17,334 for the next arm — and a wall-clock guard then
   truncates it. Budget by **steps**, not by wall-clock; if a wall-clock guard is
   unavoidable, run a throwaway warm-up arm before the confirmatory pair, or
   randomise the order and re-register.
10. **When an arm is truncated, compare at a matched step.** A truncated control
    makes a quality gate read the wrong direction: P6's registered comparison of
    A1@2000 against A0@1452 found a penalty cost of +0.061 nats, while the
    matched-step comparison found **+0.135**. Report both, and say which way the
    bias points.
11. **Build controls that can be compared at the sequence level.** A0's
    copy-position sequence being a byte-identical *prefix* of A1's and A2's is a
    stronger statement than "the log says the mask was built": it proves the
    treatment and the control saw the same positions, in the same order, on the
    same data.
12. **A diagnostic can lie too — not only a gate.** The arm's own counter
    (`n_ablated_steps`) was computed from the *intended* `use` flag, so it
    reported the behaviour the arm was supposed to have rather than the
    behaviour it had. It was worse than no counter, because a reader who
    trusted it would conclude the arm was correctly conditional. **Every
    diagnostic must be derived from the executed operation, not from the
    intent.**
13. **The selftest must exercise the runner's own construction.** The
    implementation bug was a *meaning* of `None` that differed between two
    call sites: the selftest built its sampler **without** the treatment set
    (`None` ⇒ no ablation) and the runner built it **with** it (`None` ⇒
    ablate the treatment heads). Both readings were correct locally, and the
    selftest passed while the experiment was wrong. A look-alike test proves
    the look-alike works. **Test the thing that will actually run, or the
    gap is where the bug will live.**
14. **Make the three cases impossible to confuse.** `omit the argument`, `pass
    None` and `pass a dict` are three states, and two of them meant the same
    thing in one place and different things in another. An explicit sentinel
    (`_DEFAULT`) for "use the object's default" turns a silent ambiguity into a
    type error at the call site.

### 7.1c A diagnostic that lies is worse than a gate that lies

Failure 17 deserves its own subsection, because it is the first time in this
project that the thing that lied was **not a gate**.

A gate's job is to stop a bad thing from being published. It is supposed to be
adversarial about the thing it guards. A **diagnostic** has no such job: it is
a readout, and it inherits every assumption of the code that computes it. When
the diagnostic is computed from the *intent* — from the `use` flag that decides
whether the ablation should be applied — it cannot report a bug in the
mechanism that applies it. It reports the plan.

The concrete instance. P7's conditional arms are supposed to ablate the
induction heads **only** at the steps where the model's own output is
repeating itself. The implementation's `prefill(idx, ablate=None)` and
`step(token, ablate=None)` read `None` as *"fall back to the sampler's own
default"*. The selftest constructed its sampler **without** the treatment set,
so `None` meant *no ablation* there. The runner constructed its sampler
**with** it, so `None` meant *ablate the treatment heads* there — at every
step, including the prefill. The conditional arms were the unconditional arms
wearing a different name.

Two things had to be true for this to survive until the result was read:

1. **The selftest and the runner did not exercise the same code path.** The
   selftest's version of the arm was not the runner's version of the arm.
   Every check it made was true of the wrong object.
2. **The arm's own diagnostic confirmed the intent rather than the
   behaviour.** `n_ablated_steps` was 125 for a prompt with 125 trigger steps
   — exactly the number a correct conditional arm reports — while the model was
   in fact ablated at all 200 steps. The discarded artefact is therefore
   *arithmetically identical* to the unconditional arm, and the fix predicted
   that the re-run unconditional arm must reproduce it **exactly**. It did.

The fix is two lines and one new check: an explicit `_DEFAULT` sentinel so
that *omit*, *`None`* and *`a dict`* cannot be confused; the runner builds its
sampler **without** the treatment set and passes the set explicitly at every
forward call; and the selftest's new check **T9** runs the runner's own
construction and demands that the arm is genuinely conditional
(`n_ablated_steps == n_trigger_steps < n_generated`, the first ablated step is
the first trigger step, and the conditional arm differs from its unconditional
twin). T9 **fails on the pre-fix code**, which is how it is known to work.

> **A counter that reports the intent is a rubber stamp.** The failure mode
> this project has now hit twice — once in a gate and once in a diagnostic — is
> the same one: *the thing that measures the work is written next to the thing
> that does the work, and inherits its assumptions.* The only defence that has
> worked in both cases is the same: **make the checker disagree with the code
> when the code is wrong.** Negative controls for gates; the runner's own
> construction, and an arithmetic prediction, for diagnostics.

### 7.1d The record failed in three ways at once — and one of them was the lesson we had just written down

The result was read, the verdict was published, and the correction was made in
public. Then the renderer was run to produce the machine-readable half, and it
said:

> **INCOMPLETE.** The gates G0 have no data, so no verdict is claimed.

But the selftest had **passed 29/29**. Three independent faults were stacked
between the passing selftest and the renderer, and finding them is worth more
than the verdict they delayed.

**Fault 1 — the reader could not read its own log.** `runs/p7_selftest.log` had
been written by a PowerShell `>` redirection, which writes **UTF-16LE with a
BOM**. The renderer read it as UTF-8, so every character was separated by a
NUL byte and the substring `passed,` never appeared. The gate reported *no
data* about a gate that had passed everything. This is the **same trap** that
silently swallowed the first chunk of the Kaggle log two months earlier
(§7.1b): a reader must handle the encoding the artefact *actually* has, not
the one it wishes it had. The fix is a BOM-detecting reader; the log is now
also written by the program that produces it, in a known encoding, so the
shell no longer gets a vote.

**Fault 2 — the log was stale, and nothing knew.** The log was written at
18:25. `scripts/p7_run.py` was changed at 18:48 (amendments A5 and A6). The
selftest had therefore **never been run against the code that produced the
results**, and there was no mechanism anywhere that could have noticed. A gate
that certifies a *version* must name that version. The selftest now prints the
**sha256 of every file it exercises** into its log, and the renderer compares
those hashes with the files on disk now: a changed file makes G0 **FAIL**. A
log with no marker at all also fails — a log that cannot speak about the code
cannot certify it.

**Fault 3 — the selftest was still a look-alike.** T9 was titled *"the RUNNER'S
construction"*. It re-implemented that construction **inline** — and it
re-implemented the **pre-fix** version (a sampler *carrying* the treatment
set), while the runner builds a sampler *without* it. After the `_DEFAULT`
sentinel the two behave identically, so T9 still passed and nothing was
wrong. But the check written to embody §7.1c's own lesson had not actually
embodied it: it was a look-alike, and the gap between a look-alike and the
real thing is where the next bug will live. The construction is now two named
functions, `build_arm_sampler()` and `arm_completion()`, which the arm loop
**calls** and which T9 **imports**; they cannot drift apart, because there is
only one of them.

And because a gate that has never been observed to fail is not known to work,
the renderer got **its own selftest** (`scripts/p7_report_selftest.py`, 16
checks, all PASS) which builds synthetic logs from the *real* current hashes
and proves that G0:

- PASSES a good UTF-8 log, and **PASSES the same log in UTF-16LE with a BOM**
  (the exact encoding that broke it);
- FAILS a log with one failed check;
- FAILS a log with `0 passed, 0 failed` — *a check that cannot fail is not a
  check*;
- FAILS a log with no summary line;
- FAILS a log whose hash does not match the file on disk (**stale**);
- FAILS a log with no staleness marker;
- FAILS a log missing one covered file;
- FAILS a missing log.

The refactor touched the code path that produced every published arm, so the
control and the primary arm were **re-run** and compared byte-for-byte with the
published files. The refactor changed no output.

> **Three lessons, and the third is the one to keep.**
> 1. **A reader is part of the gate.** The measurement was perfect; the thing
>    that reported it was broken.
> 2. **A log must name the version it certifies.** "The selftest passed" is not
>    a statement about anything until you can say *which code* it passed on.
> 3. **A lesson you write down is not a lesson you have applied.** §7.1c
>    argued, correctly, that the selftest must exercise the runner's own
>    construction — and the selftest written to carry that argument was itself
>    a re-implementation. **The rule has to be applied to the check that was
>    written to embody it**, because that check is the one nobody re-reads.

### 7.1e An independent confirmation from a second project: cheap measurements lie differently

Everything above was learned in this project. It is worth recording that a
**separate** pretraining run — a different architecture (a gated
linear-attention state), a different corpus, a different scale (94.9M
parameters) — reproduced the *same* failure shapes, in a different disguise,
and that the discipline written here predicted them.

The second project's story in one paragraph. Three pretraining arms at
learning rate 3e-4 diverged. A **36-minute probe** at 3e-5 appeared to fix
it: the loss descended to 5.88 nats and *held*. The write-up said so, in
bold, and cited the probe as evidence the architecture trained stably. The
full **5,444-step** run at that same learning rate then **diverged anyway**.

The five archived traces, side by side:

| run | LR | steps | minimum | @step | at the end | end − best |
|---|---|---|---|---|---|---|
| arm 1 | 3e-4 | 5,444 | 6.1209 | 130 | 25.8262 | +19.7053 |
| arm 2 | 3e-4 | 5,444 | 6.1961 | 140 | 50.9155 | +44.7194 |
| arm 3 | 3e-4 | 5,444 | 6.2562 | 140 | 31.6450 | +25.3888 |
| **probe** | **3e-5** | **800** | **5.8814** | **570** | **6.1708** | **+0.2894** |
| **re-run** | **3e-5** | **5,444** | **5.8233** | **570** | **6.8958** | **+1.0725** |

The probe and the re-run are the **same architecture, the same six datasets,
the same mix, the same seed, the same learning rate**. They have the **same
minimum, at the same step — 570**. The probe then **stopped**, sitting
**+0.289 nats above its own running minimum**, oscillating in a band, and it
**never came back down**. The re-run continued from exactly there and climbed:
+0.5 at step 1,070, +1.0 at step 1,480, guard fired at 1,530.

> **The probe was ~1.9× too short to reach the failure it was meant to exclude,
> and the band it stopped in was the precursor to the climb.**

This is §1.7 and §1.11 turned against us, and it adds three rules the first
project did not need.

**Rule 1 — a cheap probe can settle a question it is too short to settle.**
§7.1's recipe says *prove the cheap thing before the expensive thing*, and it
is right about the *ordering*. It says nothing about the *length*. The probe's
length was chosen because it finished in 36 minutes; the failure it was meant
to exclude took 1,530 steps to show itself. And the probe's **endpoint** was
checked while its **shape** was not: the endpoint said "6.1708, not
diverged", but the probe's own minimum was 5.8814 — the endpoint was **+0.289
above its own running minimum** and had never come back. A probe that ends
"not diverged yet" has measured nothing about stability unless it also ends
**at or below its own running minimum**.

**Rule 2 — a caveat on the page does not neutralise a conclusion that ignores
it.** The document already said, in its own words, *"800 steps is not 5,444 …
the re-runs are therefore the real test"* — and then, one section later,
answered the question the probe could not answer and listed the probe as a
control for stability. **When a document contains a caveat and a conclusion
that disagree, the document is inconsistent, and an inconsistent document must
not carry a verdict.** This is §7.1d's third lesson in a new place: the
lesson is written down and the conclusion does not read it.

**Rule 3 — your local copy of a published artefact can drift from the
published one.** The corpus had been built by a Kaggle kernel and published to
six public datasets, each shipping its own `tokenizer-32k-digit.json`. Later
the same corpus was rebuilt **locally**, with a **different tokenizer**. Three
tokenizers existed on one machine:

| artefact | sha256 | size |
|---|---|---|
| **published** `corpus-v3-*-data/tokenizer-32k-digit.json` | `73472b5c…` | 2,251,219 B |
| **local** `data/v3/tokenizer-32k-digit.json` | `80dcf7e3…` | 2,256,279 B |
| **local** `tokenizer-32k.json` | `f88ac0a9…` | 2,260,713 B |

The published shards were also **different files**, and the published `python`
shard **did not exist locally at all**. A probe fed the local token ids to a
model that had learned the published id space, and reported a uniform **~10.07
nats** on four of five sources, **NaN** on three slices, and a degenerate
generation (`' c c c c…'`). Read at face value, that says the model had
degenerated — and it pointed the next expensive run straight at the
architecture, which is exactly where the previous wrong answer had pointed.

What caught it was arithmetic that could not be fudged. The checkpoint carried
its **own embedded training loss** (6.1354 nats); the kernel log carried the
**mix weights** (fineweb 0.4555, python 0.1139, wikipedia 0.1139,
instructions 0.0621, stories 0.1139, drills 0.1408). The measured per-source
losses **could not average to 6.14** — solving for the missing `python` source
gives **−28 nats**. A loss cannot be negative, so one of the two numbers was
wrong and the probe had no way to say which. After re-pointing at the published
shards, the same model measured **7.33** on fineweb instead of 10.07, the NaNs
vanished, and the mix-weighted probe loss landed on the checkpoint's own loss
to within **+0.29 / +0.02 / +0.13 nats**.

> **A cheap measurement is not a weaker version of an expensive one. It is a
> different measurement, and it can be wrong in ways the expensive one never
> is. Its job is to *earn* the expensive run, not to replace its verdict.**

**And the fourth instance — a gate whose scope did not cover the failure.**
The second project had a gate asserting a retention-state norm bound of
**200**. It passed, always, on every machine. The divergence it was meant to
catch happened anyway. Read the gate's own method: it replayed 10,000
recurrent steps through **one layer** of a **randomly initialised** model,
driven by **random noise**. Two mismatches, both fatal — the wrong model state
(untrained) and the wrong input distribution (noise). Varying the scope one
factor at a time:

| condition | max\|S\| | gate verdict |
|---|---|---|
| random-init + random noise (**the gate's scope**) | 4.776 | PASS |
| trained + random noise | 4.806 | PASS |
| trained + real activations | 8.476 | PASS |
| random-init + real activations | 11.150 | PASS |

All four pass — and the largest value anywhere in that investigation was
**19.5**, against a bound of 200. The gate was not merely measuring the wrong
thing; **the quantity it bounds was never near the bound.**

> **A gate that measures the wrong thing is worse than no gate, because it is
> trusted.** A failing gate stops the work; a passing gate that guards the
> wrong condition is *silence*, and silence is read as safety.

Together these four make a single claim, and it is the claim the second
project's own divergence document now rests on: **a slow drift in which every
individual optimizer step still improves the loss is a flat direction, not a
catastrophe.** One real step from each of three checkpoints improved held-out
loss (−0.039, −0.053, −0.063 nats) and the `lr=0` control moved exactly
0.0000, while the held-out loss rose 7.53 → 8.23 across the same trajectory.
That combination rules out a bad step, a bad step size and a bad optimiser,
and points at the **geometry**: the model slides along a valley the gradient
cannot push it out of. **Look for the geometry before you buy more gradient
steps.**

> #### ⚠ The "flat direction" claim is WITHDRAWN (2026-11-30, after the corrected geometry test)
>
> The sentence above that calls the slow drift a **flat direction** is **not
> supported**, and the final imperative — *"look for the geometry before you buy
> more gradient steps"* — was addressed with a geometry probe that **falsified
> the hypothesis it set out to test.**
>
> The probe measured the loss along the optimiser's own drift direction and
> compared it with **random directions of the same length**. The drift direction
> raises the loss **several times more** than a random direction of identical
> norm.
> The surface is not flat along it: the quadratic fit beats the linear fit by a wide
> margin, with positive curvature. The drift is along a
> **curved** direction, not a flat one.
>
> **What survives:** every measurement in the paragraph above. The one-step
> result (−0.039 / −0.053 / −0.063) is real and was reproduced; the `lr = 0`
> control really did move 0.0000; the trajectory really did rise 7.53 → 8.23;
> the corpus really was exonerated. **What does not survive is the inference**
> that those facts add up to "a flat direction".
>
> **The general lesson is the important part, and it is now much sharper:** a
> mechanism hypothesis needs a **control cell**, because a measurement with no
> control cannot distinguish *"this direction is special"* from *"every direction
> is like this."* The "flat direction" reading was available from the very first
> geometry run — the curve rose, it was just never compared with anything. §7.1f
> records what the control changed, and what it took to get the control right.

### 7.1f The control cell that killed the hypothesis — and the five defects that had to be fixed before the control could be believed

The second project's divergence looked like a **flat direction**: a slow drift in
which every individual optimizer step still improved the loss. The obvious
reading is that the model is sliding along a nearly-flat valley that curves
upward, and that therefore no learning rate, no optimizer and no corpus will
fix it — the fix must be architectural. The geometry test in §7.1e was
preregistered for exactly this, and it listed its control cells as
**mandatory**, including *"a random direction of the same length, scanned the
same way, must be run — because without it, 'flat direction' is an assertion
rather than a measurement."*

**The first version of the probe did not run the control.** It measured the
loss along the optimiser's own drift direction, found a curve that rose, and
read that as "flat direction". The curve rose because the model was past the
bottom along that motion. But it would also have risen along *any* direction
on a surface with any curvature at all, and nothing in that first run could
tell the two apart.

Before the control could be run and believed, **measurement defects had to be
found and fixed — three in the first probe, and then two more in the probe
that was supposed to be the corrected one.** Every one of them was found by a
*check*, not by reading the code, and **none of them raised an exception or
printed a warning**:

| # | the defect | how it failed *silently* | what it produced |
|---|---|---|---|
| 1 | **A tied parameter voided a whole group.** The output head and the embedding were **one tensor** (`self.head.weight = self.embed.weight`), but the checkpoint carried **both** keys. `load_state_dict` wrote the perturbed key and then wrote the *unchanged* second key over the same parameter. | the group it belonged to **moved nothing at all** | a rise of exactly **+0.0000**, read as *"this group carries none of the effect"* |
| 2 | **The tied tensor was counted twice.** `named_parameters()` yields **121** unique tensors; the checkpoint carries **129** keys. Every length, every cosine and the random-direction control were computed in a space where one tensor was counted twice. | the control itself was voided — the random values drawn for the two aliases disagreed, and only one survived the load | `\|d\|` wrong by 13%, and a **control cell that did not control what it claimed to** |
| 3 | **The consistency check compared two different objectives.** It compared a gradient computed on one corpus source against the linear coefficient of a *mix-weighted* curve. | neither number was wrong; they were answers to different questions | a **"FAILED"** check that was really an **objective mismatch** |
| 4 | **The central difference was sign-flipped.** The helper that read the curve's local slope collected the `+h` index into a variable named `lo` and the `−h` index into one named `hi`, then returned `(L(−h) − L(+h)) / (2h)` — the **negative** of the central difference. | the **magnitudes were right** and the signs were exactly inverted; nothing about the output looked wrong | a **~200% disagreement on every source**, where the two numbers actually agreed to **better than 1%** — a spectacular "physical inconsistency" that was one sign |
| 5 | **The reconciliation table mixed its own objectives.** The three arms of the table whose job was to reconcile two measurements were read on **two different functions**: two on one corpus source, one on the mix-weighted loss. They coincided in the probe's short mode because the only source *was* that source; the full run has three, and they diverge. | every arm's number was individually correct and the table was still meaningless | a table about mixing objectives, quietly mixing them — the exact mistake it was written to expose, inside the write-up of the mistake |

A **sixth**, of a different kind, was then found by the second project's own
record verifier rather than by the measurement gates: the artefact carried a
`"checkpoints": {}` field that was **initialised and never filled**, so it
read as *"no checkpoints were used"* while the write-up quoted three.
Nothing read it, so nothing complained.

The first defect is the one worth dwelling on. A group that moved nothing
reported **exactly zero** — a number that looks like a clean, believable,
*negative* result. It survived an entire run. The general lesson is not about
tied parameters:

> **A zero in a decomposition probe is more often a broken probe than an inert
> group.** When a contribution comes out as exactly zero, test the probe
> before you believe the group.

Defects 4 and 5 carry a different lesson, and it is the one we would most want
a reader to take:

> **"The corrected probe" is not a state a project reaches once.** The probe
> that fixed the first three defects had **two more of its own**, both found
> only when it was run **in full** rather than in its short mode — a mode that
> is convenient for iteration and that can *hide a defect*. Every probe needs
> **its own gate**, and the gate must be exercised against the probe **as it
> will actually be run**. And a gate that has **never been seen to fail** is a
> gate nobody has tested: the sign check here was verified by **reintroducing
> the bug**, at which point the self-test reported four failures and exited
> non-zero.

Defect 5 adds one more, and it is embarrassingly simple:

> **Name the objective of every number, including the ones inside your own
> reconciliation table.** If two numbers are to be subtracted, they must be the
> same function — and that has to be checked, not assumed.

And defect 6 is the one that generalises furthest, because it is not about
measurement at all — it is about the **record**:

> **A field you write is not a field you filled, and an artefact must name the
> code that produced it.** The second project's artefact now records the
> sha256 of the probe that wrote it, so that "this artefact was produced by
> the final version of the probe" is a checkable statement rather than an
> assumption. The same rule already applied to logs in this project — *a log
> must name the version it certifies* — and it applies just as much to the
> artefacts that the numbers are read out of.

**And there is one command for the whole record.** The second project's
divergence write-up is checked by a single read-only script that runs the
probe's gates, checks that the write-up still matches its artefact, checks
**every quoted number** against the artefact using its own independent
formatting, checks that the artefact is a **full** run rather than the
probe's short mode, and prints **one table with one verdict**. It has its
own proof that it can report a failure.

> **A record that cannot be checked with one command is not a record; it is a
> folder.** A family member — or a successor picking this up cold — must be
> able to check the whole thing without being told which of sixty scripts to
> run, and must not have to guess.

**And then the control ran.** With the defects fixed, the drift direction was
compared against **random directions of the same length**, scanned the same
way:

| | |
|---|---|
| the drift direction, at α = 1 | rises **several times more** than a random direction of identical norm |
| the surface along it | **curved**, not flat — the quadratic fit beats the linear fit by a wide margin, with positive curvature |

**The "flat direction" hypothesis is dead.** The drift is along a *curved*
direction, and it is several times steeper than chance. The preregistered
verdict on the five predictions:

| | prediction | verdict |
|---|---|---|
| **P1** | the drift direction is an **ascent** direction — the model is already past the bottom along its own recent motion | **PASS** |
| **P2** | the surface along it is **curved** (positive quadratic curvature), not merely tilted | **PASS** |
| **P3** | the optimiser does **not** systematically push along that direction (\|cos\| < 0.5) | **FAIL** — it points **+0.55 → +0.78** along it |
| **P4** | the gradient is **noise-dominated** (mean pairwise cosine < 0.3) | **FAIL** — the cosine is **+0.53 → +0.60**, and the signal fraction **0.76 → 0.80**. The gradient is *consistent*, not noisy |
| **P5** | the ascent is **not** carried by one parameter group (no group exceeds 90% of the full rise) | **FAIL** — the MLP carries **96.5%**, and the tied embedding/head **84.7%** |

**The reconciliation.** Two of those measurements looked like they could not
both be true. The earlier census said that one real AdamW step from each
checkpoint *lowers* the held-out loss (0.039 / 0.053 / 0.063 nats), while the
optimiser's own stored momentum update, at the same scale, *raises* it. If
every step really lowered the loss by ~0.05 nats, 250 steps would lower it by
~12 nats — instead it rose by 0.35. **That contradiction was resolved by a third
measurement, not by argument:** the census's step included a **fresh gradient**
(it back-propagated a training batch and called `opt.step()`), while the other
measurement isolates the **stored momentum alone**. Re-running the census's step
inside the corrected probe reproduced it *exactly*, and a third arm with the
stored momentum wiped and the same fresh gradient applied came out strongly
downhill. The two measurements were never in conflict: **the fresh gradient
points downhill, the momentum points uphill, and the observed drift is their
near-cancellation.**

> **A mechanism hypothesis needs a control cell, because a measurement with no
> control cannot tell "this direction is special" from "every direction is like
> this."** And a control cell is only as good as the measurement it controls —
> here the control had to survive two of the five defects above before it could
> be believed at all.

**Where the exact figures live.** The tables above are summarised from the
second project's own write-up, where **every number is generated from the
artefact** rather than typed: `docs/PRETRAIN_DIVERGENCE.md` §3.5 is written by
`runs/_render_drift2_table.py` from `runs/dk_drift2.json`, and the renderer has
a `--check` mode that reports whether the document still matches the artefact.
That arrangement exists because of a failure in this very line of work — a
quick run's ratio and a first run's R² values were once quoted side by side,
both true, from different runs. **We quote no number here that the artefact
does not produce**, and where a figure may move with a re-run, the second
project's rendered table is the authority.

**What remains open** is stated plainly rather than dressed up. The momentum-versus-gradient direction gap, which is the most direct description of what the optimiser is doing — its own update follows the drift while its current gradient is essentially **orthogonal** to it — is now known to be the **coupling** that turns a locally-good step into a globally-rising trajectory (see below). The **carrier** has since been measured too: decomposing the checkpoint's *own* stored optimiser state into disjoint per-group displacements at the real one-step scale shows the **retention** group leading at **every** checkpoint (**43.1% / 48.4% / 60.6%** of the momentum's uphill effect), with its absolute contribution growing. The registered 60% threshold is met at only one of three checkpoints, so the classification is **`DIFFUSE`** — spread, with a clear leader. What remains open is therefore *why* that momentum points uphill: the retention write gate opening while the decay gate closes, so the state accumulates mass the read no longer uses. **No GPU run is warranted until that is isolated.**

**And the data is now exonerated, by reconstruction.** The contradiction above —
the trajectory's loss *rises* while a single step *lowers* it — was resolved by
a fourth measurement: the trainer's data policy is **seeded and deterministic**,
so its **exact** next batch can be *replayed* rather than approximated, the real
step recomputed with the checkpoint's own optimiser state, its own schedule and
its own clipping, and the held-out loss measured before and after. **0 GPU-h.**

| checkpoint | the trainer's **own** next step | the momentum **wiped** | the census's fixed batch |
|---|---|---|---|
| step 1000 | −0.0394 | −0.0514 | −0.0388 |
| step 1250 | −0.0477 | −0.0621 | −0.0527 |
| step 1500 | −0.0688 | −0.0790 | −0.0632 |

*(the change in the held-out fineweb loss caused by one optimiser step; negative
means the step LOWERS the loss.)*

The trainer's own step is **downhill at every checkpoint**, exactly like the
census's fixed batch — so **the data policy is exonerated**, and the rise comes
from the **accumulation**. The strongest supporting evidence is the middle
column: **wiping the stored momentum makes the step more downhill at 3 of 3
checkpoints.** That is the momentum-versus-gradient gap seen as a *consequence* —
the momentum carries the trajectory in a direction the current gradient does not
endorse, and that carry-over is what turns a locally-good step into a
globally-rising trajectory.

This did **not** come out cleanly. The probe's **first** full run *failed its own
cross-artefact gate* at all three checkpoints, because `Optimizer.load_state_dict`
keeps the saved state **tensors by reference** and `opt.step()` mutates them **in
place** — so every arm that loaded the same checkpoint's optimiser state advanced
a **shared** momentum. Every check *inside* each probe agreed with itself; only
the check against an **independent** measurement could see that both were wrong
in the same way. The failed artefact is **preserved**, and the four-way
interpretation was **registered before the arms ran** and is computed by code
from the artefact, so the verdict cannot be edited into a conclusion afterwards.
**An internal consistency check is not a correctness check.**

**And the carrier was then measured, which closed one more branch.** §7.1f's
control cell had measured where the parameters *move* — the drift chord, whose
largest carrier is the MLP at 96.5%. But the chord is not what moves the model;
the **momentum** is. So the next probe decomposed the checkpoint's **own** stored
optimiser state into **disjoint per-group displacements** at the **real one-step
scale**, and measured the held-out loss under each:

| checkpoint | `retention` | `mlp` | `attn` | `embed` (tied) | `norms` | total |
|---|---|---|---|---|---|---|
| step 1000 | **43.1%** | 20.8% | 5.6% | 7.6% | 0.1% | +0.014155 |
| step 1250 | **48.4%** | 26.4% | 10.6% | 5.5% | 0.2% | +0.021737 |
| step 1500 | **60.6%** | 15.9% | 8.5% | 6.4% | 0.2% | +0.017999 |

*(the group's momentum rise in the held-out fineweb loss, at the real step
scale; positive means the momentum points **uphill**.)*

**`retention` leads at every checkpoint**, and its absolute contribution grows
(+0.006106 → +0.010513 → +0.010900). The registered 60% threshold is met at
only **one** of three checkpoints, so the classification is **`DIFFUSE`** — the
effect is spread, with a clear leader. All four gates pass at all three
checkpoints, including the **cross-artefact gate** (|diff| **0.000000** against
the other probe's census arm). **0 GPU-h.**

**The two decompositions disagree, and that is a finding rather than a
contradiction.** They are *different measurements*: the chord moves the full
250-step displacement on the mix-weighted loss at one base point, and its
per-group rows are **counterfactuals that do not sum to 100%**; the carrier
moves one step's momentum on the fineweb-EVAL loss at three base points, and
its rows are a **partition** of disjoint coordinate sets. A group's parameters
can carry most of the beneficial, gradient-driven *movement* while a different
group's *momentum* carries the part that points uphill — and since the
divergence is a property of the momentum-versus-gradient gap, the momentum
decomposition is the one that speaks to it.

**What is still open is therefore narrower:** *why* the retention group's
momentum points uphill. The leading candidate is the retention write gate
opening while the decay gate closes. The mechanism is **narrowed, not known** —
and this paper does not claim it is.

### 7.1a A target is a contract, and both sides must be in the same unit
The deltakeep corpus had a target of 11,500,000 instruction tokens and produced
6,403,366. The obvious conclusion — *the source is too small* — was **false**. Two
independent accounting errors were behind it, and both are the kind that hide inside
plausible-looking code:

- **The per-source budgets were independent.** Each source received
  `share × want_tokens`, and a source that ran out of data left its budget **unspent
  and lost**. The yield was therefore **not monotonic in the target**: a 180M target
  produced 12,420,034 tokens and an 11.5M target produced only 7,255,471 — *less*.
  OpenHermes was cut off at its 45% share (5.2M tokens) although its dataset has a
  million rows.
- **The two sides of the target were measured in different units.** The collection
  counted *raw* tokens; the shards hold *written* ones, because `fit_pair` trims an
  over-long pair's prompt to fit the 1024-token window and drops a pair whose
  completion alone cannot fit. Measured: 7,255,471 raw vs 6,403,366 written — a 12%
  over-estimate.

> **A yield that *falls* when the target falls is an accounting bug, not a data
> limit.** Before concluding that a source is too small, measure what it actually
> yields and check that the number is monotonic in the target. The fix was to
> redistribute the unspent budget to the sources that still have data, and to count
> the budget with the same function that writes the shards.

### 7.1b A slug is a namespace, and Kaggle has two of them

Kaggle keeps datasets and notebooks in **separate namespaces** that share a title
space and report collisions against the wrong one. A dataset cannot be created with
the title of an existing notebook; the error says *"the requested title is already in
use by a notebook"*. The same thing happens to the **slug**: the P6 kernel declared
`id: karthikeyanv2k/p6-ul`, and Kaggle created `karthikeyanv2k/p6-anti-repetition-penalty`
— derived from the **title** — while printing one line of warning that says the id
does not resolve. Every subsequent command that named the declared slug addressed
nothing.

The two lessons that generalise:

> **A name is an address, and an address is only useful if it is the one the server
> will use.** Ask the server what it created; do not assume the field you wrote is the
> field it read.
>
> **Show the whole tree when a search fails.** The second P6 push died on
> `assert tok_hits` and the log said only `mounts: /kaggle/input/datasets` — not enough
> to tell *why*. The fixed cell prints every file under the mount root with its size,
> so the next failure of this kind is diagnosable from the log alone.

### 7.1g A tool that prints a credential error is not evidence about the credential

On 2026-11-30 the Kaggle CLI (2.2.5) refused **every** command with the banner
*"Authentication required to call the Kaggle API."* The token file existed, held a
`KGAT_` token, and the obvious conclusion — *the credential is dead; go mint a new
one* — was **wrong**.

The credential was live. `POST /api/v1/oauth2/introspect` returned **HTTP 200**
with `{"username":"karthikeyanv2k", ..., "scope":"resources.admin:*"}`. The CLI
still refused, because the response **omits the `active` field** and the client's
own code reads

```python
# kaggle/api/kaggle_api_extended.py:1610
if not response.active or not response.username:
    return None
```

`IntrospectTokenResponse.__init__` sets `self._active = False`
(`kagglesdk/security/types/oauth_service.py:379`), so **a missing field is
indistinguishable from an inactive token**. The CLI logs *"Ignoring
invalid/expired access token"* and gives up.

Two facts made the diagnosis possible, and **neither is about the token**:

- **A sibling endpoint accepted the same credential with the same headers.**
  `GET /api/v1/datasets/list` → **HTTP 200**. Same token, same
  `Authorization: Bearer`, same `User-Agent`, same host, same minute. A credential
  that works on one route and not on another is not a credential that does not work.
- **The banner is ambiguous by construction.** `kaggle/cli.py:88-90` prints the
  *same* "Authentication required" help text when `authenticate()` gives up **and**
  when a request comes back 401. The banner cannot distinguish *"no credential"*
  from *"this endpoint refused you"*.

And the second half of the fault was **independent of the credential altogether**.
`GET /api/v1/kernels/list` returns **HTTP 401 "Unauthenticated"** for *every* auth
shape tried — `Authorization: Bearer`, `X-Kaggle-Authorization`, HTTP Basic
`user:token`, and both together — while `/api/v1/datasets/list` returns 200 for all
four. The internal services answer the same way with a clearer message:
`GetKernel` → **403 `Permission 'kernels.get' was denied`**,
`GetKernelStatus` → **403 `Permission 'kernelSessions.get' was denied`**. The only
route that answers 200 is the web app's own `ListKernels`, which **ignores owner
filters** and returns other users' public kernels (`group: "MY"` → HTTP 400).

The consequences are worth stating plainly, because two of them are decisions and
one is a fact:

- **Rotating the token will not restore the CLI** and will not make kernel status
  readable. Rotation is still correct hygiene — this token was once committed, so
  by the project's own rule it is published — but it is **not a fix for this
  symptom**. Telling a family member to rotate a token "to make Kaggle work
  again" would have been a confident wrong answer.
- **Kernel status cannot be read from this machine.** The honest statement is
  therefore *"this tool cannot see it"*, not *"nothing is running"*. (Separately:
  nothing was running. Every experiment on this day was CPU-only on local
  checkpoints — **0 GPU-hours**.)
- **The datasets endpoints still work**, which is the part the corpus publish and
  verify path needs.

> **A tool that prints a credential error is not evidence about the credential.**
> Calibrate a diagnostic against a known-good signal on the same host, with the same
> credential and the same headers, before believing it. And when one endpoint family
> refuses you, ask whether the refusal is about *you* or about *that family*.

### 7.2 The transferable statement

The first lesson is a warning about automation. The second is a warning about
*methodology*:

> **A fix that is not proved against the real artefact is not a fix** — and a gate that
> has never been observed to fail is a gate that has never been tested.

Both are the same idea applied at different levels, and both are cheap to state and
expensive to learn. On a $0 free tier, where a silently broken pipeline yields a
plausible null result rather than an error, this is the difference between a research
instrument and an expensive way of generating plausible noise.

---

## 8. Reproducibility

Everything in this paper is reproducible from the repository, at $0.

| artefact | path | sha256 (prefix) |
|---|---|---|
| corpus `train.bin` | `kaggle/out_data/pretrain_data/train.bin` | `a57430fc…` |
| corpus `val.bin` | same directory | `85f414dd…` |
| tokenizer | same directory | `26b1f9c6…` |
| craft checkpoint | `karthikeyanv2k/p4-craft-ckpts` | `e6d9fd6077297de5…` |
| base checkpoint | `karthikeyanv2k/p4-craft-ckpts` | `55b1755614509ee2…` |
| model code | `model/gpt.py` | `36ae7f4f3b54e3cc…` |
| P5 read code | `eval/p5_induction.py` | `f226d72380094e96…` |
| fast sampler | `eval/fast_sample.py` | `130cc344…` |

The fast sampler (`eval/fast_sample.py`) is validated against `GPT.forward`:
prefill logits within **7.6e-06** (126M) and **9.5e-06** (44M), identical greedy token
ids, and it reproduces P4's published craft completion exactly — at 26 tok/s on the
126M model. `model/gpt.py` was **not modified** for any experiment; the P6 trainer
re-implements the forward pass instead, and a selftest proves CE and logit equality
to **0.00e+00**.

The handover archive `df_lite_handover.zip` (8.4 MB, 1,246 files as of the
2026-11-30 rebuild) contains the code,
the preregistrations, the result documents, the raw read outputs, this paper, and the
push-ready Kaggle notebook. Two details matter for the handover:

- **The archive's own sha256 is in the SIDECAR** `df_lite_handover.zip.sha256`, next to
  the archive — *not* inside it. A file cannot contain its own hash: writing the hash
  into a document that is inside the archive changes the archive, and therefore the
  hash, forever. The archive instead carries `CHECKSUMS.txt`, which lists the sha256 of
  every one of its other 1,246 members; the builder verifies every one of those
  against the archive before it prints a verdict, so a corrupt transfer is detected
  even without the sidecar. **The member count and the archive's hash both change
  whenever the content changes** — read them from the sidecar, never from a document
  that quotes them. (This paragraph is itself an instance of the rule: the numbers
  above were stale by one rebuild, 1,122 files and 7.8 MB, before they were checked
  against the archive the builder had just written.)
- **The build is byte-reproducible.** Two consecutive builds of unchanged content
  produce the identical archive and therefore the identical hash. (The first version
  did not: `zipfile.writestr` stamps the current time into the entry, so every rebuild
  produced a different hash — a hash that changes every time you rebuild it is a hash
  nobody can check.)

---

## 9. Conclusion

Three results, two of them negative, all of them preregistered:

1. **Capacity at a fixed token budget is worth a small, stable, still-growing loss
   gap** — 0.255 nats at 1.47B tokens, sign-stable across 44 of 45 evaluations — and
   costs 2.17× the wall clock per token. The apparent early advantage of the smaller
   model is a warmup artefact, and saying so is part of the result.
2. **The induction circuit is not emergent at this scale.** It is already present and
   deployed at 43.7M, with a *stronger* dominant head than the 126M model's. Scale
   bought head count, not mechanism.
3. **Degenerate repetition is an argmax attractor, not a training defect.** It is
   eliminated at decoding time for free; and the preregistered training-side
   counterfactual, once run, showed that the common training-side fix **breaks the
   loop by destroying the induction circuit** (second-copy accuracy 0.674 → 0.040,
   with the causal head ablation going from a 69.5% gain reduction to none), costs
   0.06–0.14 nats of quality, and is beaten on *both* axes by the smallest dose in
   the ladder.
4. **The induction circuit is NOT what makes the loop — and we got this wrong first.**
   P6's two stacked inferences (the penalty broke the loop; the penalty destroyed the
   circuit) did not license the joint claim, and P7 falsified it directly: removing
   the induction heads at decode time, with the circuit demonstrably gone and the
   placebo demonstrably intact, **did not break the loop** (copy8 −0.039, CI
   [−0.176, +0.092]; the sentence-level loop rate went *up*, 35% → 60%). **The
   repetition is a generic argmax attractor and the induction circuit is one route
   into it, not the mechanism of it.** The best circuit intervention we found —
   conditional on an 8-token self-repeat trigger — reaches copy8 −0.193
   [−0.285, −0.113] with 0 of 20 completions made worse, but the decoding fix
   remains 3.8× better (−0.742, 0.0% loop rate) and **the decoding fix is still
   the answer.**

And one methodological result, which we believe is the most transferable thing here:

5. **Nineteen characterized failure modes of automated verification were found — sixteen
   of them gates that reported success while the thing they guarded was wrong.** On a
   free tier this is not a minor annoyance — it is the difference between a result and
   a plausible fiction. The recipe that fixed them is short: check the artefact, prove
   the fix exhaustively against the real thing, give every gate a negative control, and
   make staleness detectable. Four further rules came out of the same work and are
   stated in §7.1a–7.1b, §7.1g and §7.1 rules 8–11:
   **a target is a contract whose two sides must be measured in the same unit**, **a
   slug is a namespace address that the server may derive differently than you
   declare**, **a reference is an estimate whose own error bar must be measured
   before you blame the treatment**, **the control must not be the arm that pays the
   cold-cache cost**, **a truncated control makes a quality gate read the wrong
   way**, and **a tool that prints a credential error is not evidence about the
   credential**. P7 added a seventeenth instance with a twist: **a diagnostic can lie
   too**, and **a selftest that exercises a look-alike of the code that will actually
   run proves nothing** (§7.1c, LESSONS.md §1.12) — and then an eighteenth, in the
   opposite direction: **a reader that cannot read its own log reports "no data"
   about a gate that passed everything**, and **a log must name the version it
   certifies** (§7.1d). The nineteenth was found while checking whether anything was
   running on Kaggle: **the CLI's own authentication check called a live token
   "expired"**, because a response field it required was *absent* and its type
   defaults that field to `False` — and a sibling endpoint answered HTTP 200 with
   the same token and the same headers (§7.1g).

And one result that is, we think, the most useful thing in this paper for anyone
doing interpretability work:

6. **A preregistration that can falsify its own conclusion is worth more than a
   preregistration that cannot.** P6 was well-run and its conclusion was wrong,
   because the conclusion was a *joint* claim its two separate measurements could
   not support. P6's own verdict named the two ways out, and we took one and it
   produced a **public correction**. The preregistration for P7 included, in
   advance, the sentence: *"a G1 FAIL with a healthy control means P6's central
   claim is WRONG and must be corrected in public."* That sentence was written
   before any arm ran, and it is the reason the correction was made calmly
   instead of argued about.

And a final methodological result, from a **second, independent project** with a
different architecture, a different corpus and a different failure (§7.1e):

7. **A cheap measurement is not a weaker version of an expensive one — it is a
   different measurement, and it can be wrong in ways the expensive one never
   is.** A 36-minute probe appeared to prove that a divergent pretraining run
   trains stably at a 10× smaller learning rate. The full 5,444-step run at
   that same learning rate **diverged anyway**: the probe had been **~1.9× too
   short** to reach the failure it was meant to exclude, and it had ended
   **+0.289 nats above its own running minimum** without ever coming back
   down. Two more instances followed in the same project: a probe that fed the
   model **local token ids instead of the published ones** (three different
   tokenizers on one machine) reported a uniform 10.07-nat loss with NaNs and
   degenerate text, caught only by an arithmetic reconciliation that could not
   be fudged; and a gate asserting a state-norm bound of **200** while the
   trajectory's largest value was **19.5**, because it measured a
   **random-init model on random noise** while the failure needed a **trained
   model on real data**. The transferable rules: **a probe's length must be
   justified by the failure's timescale and its result judged by its shape, not
   only its endpoint**; **a caveat on the page does not neutralise a conclusion
   that ignores it**; **your local copy of a published artefact can drift from
   the published one**; and **a gate's scope must cover the conditions in which
   the failure occurs**. A slow drift in which every individual optimizer step
   still improves the loss is a **flat direction, not a catastrophe** — look
   for the geometry before you buy more gradient steps.
   > **⚠ WITHDRAWN IN PART (2026-11-30).** The measurements stand; the
   > **"flat direction"** inference does not. The drift direction is **several
   > times steeper** than a random direction of the same length and the surface
   > along it is **curved**. See §7.1e
   > for the withdrawal and §7.1f for what replaced it.

And the last methodological result, from the same second project — the one that
turned a hypothesis into a measurement:

8. **A mechanism hypothesis needs a control cell, and a control cell is only as
   good as the measurement it controls.** The "flat direction" hypothesis for
   that project's slow drift was preregistered with a **random direction of the
   same length** as a *mandatory* control. The first version of the probe did
   not run it; it measured a curve that rose and called it "flat". When the
   control finally ran, the hypothesis **died** — the drift direction raises
   the loss **several times more** than random directions of the same length,
   and the surface along it is **curved**. Getting to a control that could be
   believed took **six defects** — five in the measurement, one in the record —
   each found by a *check* rather than by reading, none of which raised an
   exception: a **tied parameter** that silently voided an entire group of the
   experiment (the group moved nothing and reported exactly **+0.0000**, which
   was read as a finding); a **double-counted tensor** that put every length and
   every cosine — *and the control cell itself* — in the wrong space; a
   consistency check that compared two **different objectives**; a **sign-flipped
   central difference** whose magnitudes were right and whose signs were exactly
   inverted, which manufactured a spectacular "~200% physical inconsistency"
   where the two numbers actually agreed to **better than 1%**; a reconciliation
   table that **mixed its own objectives** — the exact mistake it was written to
   expose; and an artefact that carried a **field it never filled** while the
   write-up quoted three checkpoints. The transferable rules: **a mechanism
   hypothesis needs a control cell**, because a measurement with no control
   cannot tell *"this direction is special"* from *"every direction is like
   this"*; **a zero in a decomposition probe is more often a broken probe than
   an inert group**; **"the corrected probe" is not a state a project reaches
   once**, and a gate that has never been seen to fail is a gate nobody has
   tested; **name the objective of every number**, including the ones inside
   your own reconciliation table; **an artefact must name the code that produced
   it**; and **a record that cannot be checked with one command is not a
   record, it is a folder** (§7.1f).

The model is worth approximately nothing as a product. The knowledge is worth
something: it is a reproducible instrument, a set of preregistrations whose verdicts
are already final, and a body of hard-won procedural knowledge about running
science on free compute without being lied to by your own tooling.

---

## Appendix A — the full preregistration ledger

| prereg | status | amendments | arms/arms trained |
|---|---|---|---|
| `P4_PREREG.json` | closed, 4/4 PASS | A1–A6 | 1 craft run (2 sessions) |
| `P5_PREREG.json` | closed, 6/6 PASS | A1 (parameter count correction) | 0 (CPU reads) |
| `P6_PREREG.json` | **closed** — G1 PASS, G3 FAIL (G0/G2/G4 FAIL); the *joint* claim is **withdrawn by P7** | A1–A10 (A5–A10 packaging-only) | 4 of 4 (A0 truncated at 1,452 steps) |
| `P7_PREREG.json` | **closed** — G0/G2/G3/G4/G5 PASS, **G1 FAIL** → P6's central claim corrected in public (§5.5) | A1–A8 | 0 trained (11 CPU arms) |

Amendments A5 and A6 to the P6 preregistration are **packaging only**: they fix the
notebook's import closure and the existence of the datasets the kernel mounts. They
change no threshold, no metric, no prompt, no seed, no penalty, no schedule, no arm
and no interpretation rule, and they were written with `before_any_arm_was_trained:
true`.

**The P7 amendments are of a different kind and are listed here in full**, because
their honesty is the point:

| id | when | what changed | did any threshold change? |
|---|---|---|---|
| A1 | after C0's file existed | a **disclosure** added to the renderer: the explicit control is byte-identical to P6's published SDPA baseline on 20/20 prompts | **no** |
| A2 | after C0's file existed | **a real bug fixed**: `ablate=None` meant "fall back to the sampler's default", so the conditional arms were ablated at *every* step. Fixed with a `_DEFAULT` sentinel; new selftest check T9 runs the runner's own construction | **no** |
| A3 | after C0's file existed | two renderer bugs fixed (a `KeyError` on the disclosure, and a missing arm falling through to an **unsupported verdict sentence**) | **no** |
| A4 | after C0's file existed | **the prediction A2 made was checked and confirmed**: the re-run unconditional arm reproduces the discarded conditional arm **exactly**, 20/20 byte-identical | **no** |
| A5 | after C0's file existed | a one-line **import fix** in the G5 read, caught by a dry-run before the reads were launched | **no** |
| A6 | after C0's file existed | a **CLI-dispatch fix**: `--circuit --g5` had also re-run all 11 generation arms | **no** |
| A7 | after C0's file existed | the **renderer** gained the registered dose-ladder rule and the per-prompt behaviour table | **no** |
| A8 | after C0's file existed | **gate G0 was strengthened and the look-alike removed**: the renderer could not read its own UTF-16 log; the log was stale relative to the code; T9 re-implemented the runner instead of importing it. Now: a BOM-aware reader, a **staleness marker** (sha256 of every exercised file), T9 imports the runner's construction, a new T10 proves the `_DEFAULT` sentinel is live, and a **16-check renderer selftest proves G0 can fail**. The selftest went from 29 checks to 32 | **no** — the criterion is unchanged; only its ability to *measure* the criterion changed |

Every gate (G0–G5), every threshold, the primary metric (copy8), the arms, the seeds,
the prompts, the decoder, `max_new 200`, the statistical method, the intervention
definition, the head sets, the placebo sets, the trigger (k = 8), the interpretation
table and the stopping rule are **identical to the registration**. The amendments
fixed the *implementation* and the *renderer*; they never moved a threshold.

## Appendix B — a note on the 5-session Kaggle limit

Five concurrent CPU sessions per account is the real concurrency limit of the free
tier, not the 30 GPU-hours. All six corpus builds therefore run as an orchestrator
with a DEFERRED-push queue: a push refused by the session limit is not a failure, it
is a deferral, and it costs nothing to retry. The `datasets create`-on-existing-slug
trap (§7) also shows why the runner must check for a *typed* success string rather
than an exit code — the CLI can return 0 and print an error.
