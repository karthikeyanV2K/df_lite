# df_lite — a from-scratch English LM as a *research instrument*

**<https://github.com/karthikeyanV2K/df_lite>** — the code, the paper, every
preregistration and every result are public here. The corpus and the
checkpoints are public Kaggle datasets. Nothing needs an account.

Two autoregressive transformers, trained from scratch on an identical corpus with an
identical tokenizer and an **identical token budget of 1,474,560,000 tokens**,
differing only in capacity (43,724,288 vs 125,854,464 parameters).

Everything here was produced on **Kaggle's free GPU tier** — 30 GPU-hours a week,
$0 spent, and a standing prohibition on using the family laptop's GPU. The model
was built as an **instrument for controlled experiments**, not as a product: small
enough to read on a laptop, cheap enough to re-run, simple enough that every
parameter and every mechanism can be accounted for.

> **The headline is not the model.** It is that three questions usually answered
> by assertion were answered by measurement, and one of the three came out
> **negative**.

---

## The four experimental findings

| # | Question | Answer | Evidence |
|---|---|---|---|
| **P4** | Does capacity at a fixed token budget produce a measurable behavioural change? | **Yes, and the gap grows.** −0.2553 nats on a harmonized evaluator; the sign is stable across **44 of 45** common evaluations; the magnitude *widens* across the budget rather than closing | `P4_RESULT.md` |
| **P5** | Is the induction head an *emergent* property of scale? | **No.** At 43.7M the model already has a dominant induction head whose measured strength **exceeds** the 126M model's best (excess 0.848 vs 0.826). Scale at this budget adds more *weak* heads (19 vs 5), not a stronger one | `P5_RESULT.md` |
| **P6a** | Is degenerate repetition a training defect to be fixed by a training penalty? | **No — and the fix is free.** Greedy decoding produces a repeated 8-gram in **20/20** completions. Temperature 1.0 + top-k 50 drives the self-copy rate to **~0 at zero training cost**, because the failure is an **argmax attractor**, not a corrupted representation | `PAPER.md` §5, `data/curves/DECODE_SWEEP.md` |
| **P7** | …and is the induction circuit *what makes* the loop? | **No — and this corrected a published claim of ours.** Removing the induction heads at decode time, with the circuit demonstrably gone and a random-head placebo demonstrably intact, **did not break the loop**: the sentence-level loop rate went **up**, 35% → 60%. The repetition is a **generic argmax attractor**; the induction circuit is one route into it, not the mechanism of it | `P7_RESULT.md`, `PAPER.md` §5.5 |

## And one methodological finding from a second project

| Question | Answer | Evidence |
|---|---|---|
| A trajectory's loss **rises** while a single optimiser step **lowers** it — how do you settle that? | **By reconstructing what actually happened, not by argument.** The trainer's data policy was seeded and deterministic, so its **exact** next batch could be *replayed* rather than approximated, the real step recomputed with the checkpoint's own optimiser state, and the held-out loss measured before and after — **0 GPU-hours**. The answer: **the data is exonerated** (the trainer's own step is downhill at every checkpoint), so the rise is the **accumulation**. The control arm is the best evidence — **wiping the stored momentum made the step more downhill at 3 of 3 checkpoints** | `PAPER.md` §7.1f, `LESSONS.md` §6.6, and the other repo's `docs/PRETRAIN_DIVERGENCE.md` §3.6 |

The probe's **first** run **failed its own cross-artefact gate**, because
PyTorch's `Optimizer.load_state_dict` keeps the saved state tensors **by
reference** and `opt.step()` mutates them **in place** — so every arm shared
one momentum. Every check inside each probe agreed with itself; only the check
against an **independent** measurement could see it.
**An internal consistency check is not a correctness check.**

**P6's training-side counterfactual is closed** — four arms, a control, a paired
bootstrap with 10,000 resamples, and thresholds fixed before any arm was trained
(`P6_PREREG.json`, amendments A1–A10, all filed before the first step).

**Verdict: G1 PASS / G3 FAIL.** The penalty *does* break the loop (copy8 −0.746,
95% CI [−0.811, −0.680], McNemar p = 0.0010) — but it does so by **destroying the
induction circuit** (second-copy accuracy 0.674 → 0.040; the top-3-head ablation
that removes 69.5% of the circuit's gain in the control now removes **nothing**),
it costs 0.06–0.14 nats of quality, and the smallest dose in the ladder beats
every larger one on both axes. **The training-side fix buys a worse self-copy rate
than a temperature, and pays for it with a destroyed capability.**

See [`P6_RESULT.md`](P6_RESULT.md) (machine half) and
[`P6_ANALYSIS.md`](P6_ANALYSIS.md) (the honest reading: the G0 diagnosis, the bias
directions, and what the run cannot support).

### ⚠ P6's *joint* claim is withdrawn (2026-11-29, after P7)

P6's registered verdict ended with *"the loop and the copy are the same circuit at
this scale"*. **That sentence is withdrawn.** P7 took the decode-time route P6's own
verdict named, removed the circuit directly from a model that was never trained, and
the loop did not break — it got worse. What survives from P6 is every **measurement**;
what does not survive is the **causal inference** that joined two well-measured facts
into a third claim neither could carry.

**Corrected statement:** *the repetition is a generic argmax attractor and the
induction circuit is one route into it, not the mechanism of it.* **The decoding fix
is still the answer** — and more firmly than before: the best circuit intervention
reaches copy8 −0.193, while four lines of decoder logic (`no_repeat_4gram`) reach
−0.742 with a 0.0% loop rate.

P7's preregistration said this out loud **before any arm ran**: *"a G1 FAIL with a
healthy control means P6's central claim is WRONG and must be corrected in public."*
That sentence is why the correction was made calmly instead of argued about.

### The fourth finding — the one most worth stealing

> **A gate that reports success while the thing it guards is wrong is worse than
> no gate.**

**Sixteen** such gates were found and fixed in this project — nineteen
characterized failure modes in all, once the diagnostics and readers are
counted. Including one that
wrote `leak_found: false` into a corpus manifest while a real train/eval leak ran
through the data; one that passed a Kaggle notebook whose embedded modules could
not be imported; one whose "guard" was a **tautology** — `(p.parent / 'x').name != 'x'`
is false for every possible parent, because `.name` is the last component of a path
*construction*, not an existence check; one that checked a string in a
metadata file that the server **never reads**; one that compared a measurement
against a **48-window point estimate** whose own error bar was wider than the band
built around it; and one whose **wall-clock guard truncated whichever arm ran
first** — which was the control.

And P7 added a seventeenth with a twist that matters more than the count: **a
diagnostic can lie too, not only a gate.** The arm's own counter reported the
behaviour the arm was *supposed* to have — "ablated at the 125 trigger steps" —
while the model was in fact ablated at all 200. A counter that reports the intent
is a rubber stamp. The defence is the same one that works for gates: **make the
checker disagree with the code when the code is wrong.** Here that meant a new
selftest check that runs the **runner's own construction** of the arm, because the
original selftest had exercised a *look-alike* of it and passed anyway.

Then, **after the verdict was published**, an eighteenth fault appeared — this
one in the *safe* direction. The renderer could not read its own log (the log was
UTF-16, the reader assumed UTF-8), so it reported **"the gates G0 have no data"**
about a selftest that had **passed 29/29**; and the log was **stale** — it
predated the code it was supposed to certify, and nothing anywhere could tell.
The fixes: a BOM-aware reader, a **staleness marker** (the sha256 of every file
the selftest exercises, compared against the files on disk now, so a changed file
*fails* G0), and a **16-check renderer selftest** proving the gate can fail.

And a nineteenth, in the direction everyone eventually meets: **a tool that
prints a credential error is not evidence about the credential.** The Kaggle CLI
refused every command with *"Authentication required"*, and logged *"Ignoring
invalid/expired access token"* — about a token that was **live**: the same token
listed datasets with HTTP 200 on the same host in the same minute. The CLI's
introspection required a response field (`active`) that the server **omits**, and
the client's type defaults a missing field to `False`. The fix was not a new
token; it was a **control call to a sibling endpoint**. (PAPER.md §7.1g)

The recipe we converged on: **check the artefact, not the report; prove every fix
against the real artefact; give every gate a negative control; make staleness
detectable; make the unknown case a failure; measure the yardstick before you
blame the treatment; derive every diagnostic from the executed operation,
not from the intent; make the reader as robust as the gate; and calibrate a
diagnostic against a known-good signal before believing it.**

See [`PAPER.md`](PAPER.md) §7 — the fullest write-up.

### The fifth finding — a cheap measurement is a *different* measurement

> **A cheap measurement is not a weaker version of an expensive one. It is a
> different measurement, and it can be wrong in ways the expensive one never
> is. Its job is to *earn* the expensive run, not to replace its verdict.**

This one is not from this project. It comes from a **second, independent**
pretraining run — different architecture, different corpus, different failure —
and it is here because it **confirmed the shapes above in a new disguise**, and
because the rules it produces are the ones a reader of this repository is most
likely to need.

A **36-minute probe** appeared to prove that a divergent pretraining run trains
stably at a 10× smaller learning rate: the loss descended to 5.88 nats and
*held*, and the write-up said so in bold. The full **5,444-step** run at that
same learning rate then **diverged anyway**.

The two traces are the same architecture, the same six datasets, the same mix,
the same seed, the same learning rate — and they have the **same minimum, at
the same step (570)**. The probe then **stopped**, sitting **+0.289 nats above
its own running minimum**, oscillating in a band, and it **never came back
down**. The re-run continued from exactly there and climbed: +0.5 at step
1,070, +1.0 at step 1,480, guard fired at 1,530. **The probe was ~1.9× too
short to reach the failure it was meant to exclude.**

Three rules, each from a different failure:

1. **A cheap probe can settle a question it is too short to settle.** Its
   length must be justified by the failure's timescale, and its result judged
   by its **shape**, not only its endpoint: a probe that ends "not diverged
   yet" has measured nothing about stability unless it also ends **at or below
   its own running minimum**. And a caveat on the page does not neutralise a
   conclusion that ignores it — that document already said *"800 steps is not
   5,444 — the re-runs are therefore the real test"*, one section before
   answering the question the probe could not answer.
2. **Your local copy of a published artefact can drift from the published
   one.** Three tokenizers existed on one machine. A probe fed the model
   *local* token ids instead of the *published* ones and reported a uniform
   10.07-nat loss with NaNs and degenerate text — and was caught only by an
   arithmetic reconciliation that could not be fudged: the measured per-source
   losses could not average to the checkpoint's own embedded loss (solving for
   the missing source gave **−28 nats**).
3. **A gate's scope must cover the conditions in which the failure occurs.** A
   gate asserting a state-norm bound of **200** passed on every machine while
   the trajectory's largest value was **19.5** — because it measured a
   **random-init model on random noise** while the failure needed a **trained
   model on real data**.

And the shape of the failure itself: **a slow drift in which every individual
optimizer step still improves the loss is a flat direction, not a
catastrophe.** One real step from each of three checkpoints improved held-out
loss (−0.039, −0.053, −0.063 nats) and the `lr=0` control moved exactly
0.0000, while the held-out loss rose 7.53 → 8.23 across the same trajectory.
That rules out a bad step, a bad step size and a bad optimiser, and points at
the **geometry**. Look for the geometry before you buy more gradient steps.

> **⚠ WITHDRAWN IN PART (2026-11-30).** Every measurement above stands. The
> **"flat direction"** inference does not: the geometry probe was run, and the
> drift direction raises the loss **several times more** than a random direction
> of the same length, with a **curved** surface along it. The hypothesis was
> killed by its own control cell. The replacement
> rule — **a mechanism hypothesis needs a control cell** — is in `PAPER.md`
> §7.1f.

See [`PAPER.md`](PAPER.md) §7.1e–§7.1f and [`LESSONS.md`](LESSONS.md)
§1.14–1.16 and §7 rules 59–62.

### The sixth finding — a hypothesis without a control cell is a belief

> **A measurement with no control cannot tell "this thing is special" from
> "everything behaves like this." A control cell is what turns a story into a
> test — and a control cell is only as good as the measurement it controls.**

The fifth finding ended with a hypothesis: the slow drift looks like a **flat
direction**. The geometry probe was preregistered to test it, with a **random
direction of the same length** listed as a *mandatory* control.

**The first version of the probe did not run the control.** It measured the
loss along the optimiser's own drift direction, found a curve that rose, and
read that as "flat direction". But the curve would have risen along *any*
direction on a surface with any curvature at all, and nothing in that run
could tell the two apart.

When the control finally ran, the hypothesis died: **the drift direction
raises the loss several times more than random directions of the same
length.** The surface along it is **curved**, not flat. The prediction is
withdrawn in place in every document that carried it.

And getting to a control you can believe took **six defects** — five in the
measurement and one in the record — each found by a *check* rather than by
reading, none of which raised an error:

- A **tied parameter** (the output head and the embedding were one tensor)
  silently voided an entire group of the experiment. The group moved
  **nothing** and reported exactly **+0.0000** — a number that looks like a
  clean negative result and survived a whole run.
- The same tie made the checkpoint's key count **129** while the model has
  **121** unique tensors, so every length and every cosine was computed in a
  space where one tensor was counted twice — **including the control cell
  itself**.
- A consistency check compared a gradient computed on **one** corpus source
  against a curve averaged over **several**. It "failed" because they answer
  different questions.
- The helper that read the curve's **local slope** returned the *negative* of
  the central difference. The magnitudes were right and the signs were exactly
  inverted, which manufactured a spectacular "**~200% physical
  inconsistency**" where the two numbers actually agreed to **better than
  1%**.
- The reconciliation table — the one whose whole job was to stop two
  measurements being mixed — was read on **two different objectives**, because
  two of its arms used one corpus source and the third used the mix. They
  coincided in the probe's short mode and diverged in the full run.
- The artefact carried a **`"checkpoints": {}`** field that was initialised
  and never filled, so it read as *"no checkpoints were used"* while the
  write-up quoted three. Nothing read it, so nothing complained.

> **A zero in a decomposition probe is more often a broken probe than an inert
> group. "The corrected probe" is not a state a project reaches once. A gate
> that has never been seen to fail is a gate nobody has tested. If two
> numbers are to be subtracted, they must be the same function — name the
> objective of every number, including the ones inside your own reconciliation
> table. A field you write is not a field you filled, and an artefact must
> name the code that produced it.**

And the whole second project's record is now checked by **one** read-only
command that prints **one table with one verdict** — with its own proof that
it can report a failure:

```
python runs\verify_all.py
```

See [`PAPER.md`](PAPER.md) §7.1f and [`LESSONS.md`](LESSONS.md) §7 rules
59–69.

---

## Start here

| If you want… | Read |
|---|---|
| **The handbook — everything we learned, written to be taught** | **[`LESSONS.md`](LESSONS.md)** |
| The whole thing, in order | [`PAPER.md`](PAPER.md) |
| What to read if you have 10 minutes | `PAPER.md` abstract + §7 |
| The preregistered experiments and their verdicts | `P*_PREREG.json`, `P*_RESULT.md` |
| P6 — the machine half and the honest reading | [`P6_RESULT.md`](P6_RESULT.md), [`P6_ANALYSIS.md`](P6_ANALYSIS.md) |
| How to hand this to someone else | [`FAMILY_HANDOVER.md`](FAMILY_HANDOVER.md) |
| The knowledge, written to be taught | [`KNOWLEDGE_TRANSFER.md`](KNOWLEDGE_TRANSFER.md) |
| Everything the project knows about running science on free compute | [`CODEBASE_ANALYSIS.md`](CODEBASE_ANALYSIS.md) |
| The critique of the entire project | [`AUDIT.md`](AUDIT.md) |

---

## What is in the repository

```
model/gpt.py              decoder-only Transformer: RMSNorm, RoPE, SwiGLU, tied embeddings
train/train.py            the original training + exact-match evaluation
train/pretrain_ul.py      the P6 trainer - re-implements the forward instead of editing gpt.py
eval/p5_induction.py      the induction-circuit read (C1-C6)
eval/fast_sample.py       KV-cached sampler, 26 tok/s on 126M, bit-identical outputs
scripts/                  every gate, proof script and report generator
runs/                     the proof scripts that demonstrate the failures were real
data/curves/              the raw read outputs behind every number in the paper
kaggle/                   the push-ready notebooks
```

`model/gpt.py` was **not modified for any experiment**. The P6 trainer re-implements
the forward pass and a selftest proves CE and logit equality to **0.00e+00**.

### Reproducing it

Everything needed to reproduce the published results is **public** — no
account, no token, no quota:

```powershell
# the corpus (4,000,000,000 B train.bin + val.bin + the 16k BPE tokenizer)
python -m kaggle datasets download karthikeyanv2k/p6-lm44m-pretrain-data -p .
# the checkpoints: the 126M craft model and the 44M base model
python -m kaggle datasets download karthikeyanv2k/p4-craft-ckpts -p .
```

| Kaggle dataset | What | Size |
|---|---|---|
| [`karthikeyanv2k/p6-lm44m-pretrain-data`](https://www.kaggle.com/datasets/karthikeyanv2k/p6-lm44m-pretrain-data) | the tokenized corpus — `train.bin`, `val.bin`, `tokenizer.json` | 3.14 GB |
| [`karthikeyanv2k/p4-craft-ckpts`](https://www.kaggle.com/datasets/karthikeyanv2k/p4-craft-ckpts) | the 126M craft checkpoint and the 44M base checkpoint | 1.38 GB |
| [`karthikeyanv2k/p3-common`](https://www.kaggle.com/datasets/karthikeyanv2k/p3-common) | the P4/P5 read set | 0.5 MB |
| [`karthikeyanv2k/p2-common-readset`](https://www.kaggle.com/datasets/karthikeyanv2k/p2-common-readset) | the P2 read set | 1.0 MB |
| [`karthikeyanv2k/p2-seed31415-ckpts`](https://www.kaggle.com/datasets/karthikeyanv2k/p2-seed31415-ckpts) | the P2 seed-control checkpoints | 232 MB |

The hashes of every one of those files are pinned in `MANIFEST.md`, and
`data/p3_input_hashes.json` pins the corpus the checkpoints were actually
trained on. Verified with **no token at all**: the file lists are readable,
`val.bin` downloads, and its sha256 is byte-identical to the pinned value.

The gates and the proofs need no GPU:

```powershell
python scripts/p6_notebook_compile_check.py
python scripts/p6_push_check_selftest.py
python scripts/redact_private_identities.py --check
```

Training and the GPU read phase need Kaggle's free tier. The circuit read is
CPU-only and byte-identical to the GPU one.

---

## Two honest notes

**The model is worth approximately nothing as a product.** A 126M-parameter model
trained on 1.47B tokens of FineWeb is what it is. The value here is the
*instrument* and the *record*: preregistrations whose verdicts are already final,
and a body of hard-won procedural knowledge about running science on free compute
without being lied to by your own tooling.

**Third-party identifiers have been redacted.** Three Kaggle account names
belonging to other people (family members whose consent has not been obtained)
were replaced with stable pseudonyms in this repository and its history. No
threshold, seed, metric or verdict changed. The redaction is documented and
auditable in [`REDACTIONS.md`](REDACTIONS.md), and the map is re-derivable from the
owner's own machine with one command.

---

## Licence

CC0 1.0 Universal — see [`LICENSE`](LICENSE). This matches the licence already
declared on the project's Kaggle datasets, and places no restriction on reuse,
including commercial teaching use.
