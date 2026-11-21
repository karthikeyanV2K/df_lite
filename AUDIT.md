# AUDIT — is the result real, or did we overfit the story?

**Date:** 2026-11-14 (verdict rows and §8–9 extended 2026-11-16 with P0.2, P0.4, P0.5, P0.5b and P0.5c)
**Scope:** the 44M language-model run (S3 baseline, formerly mislabeled Stage C) and OBSERVE-1 (Arm A / Arm C v2)
**Verdict in one line:** the model is not overfit; the *interpretation* was.

---

## 1. Verdict

| Question | Answer | Evidence |
|---|---|---|
| Did the 44M LM memorize its corpus? | **No** | train 3.5803 vs val 3.5610 on the edu region, gap **-0.019** |
| Is val_loss 3.52 a fair held-out number? | **Yes**, for FineWeb-Edu text | 327,680 held-out tokens, 40 batches, same methodology as training |
| Did OBSERVE-1 reproduce? | **Yes**, 0.967 / 0.973 / 1.000 at k=8 | 3 seeds, same checkpoints |
| Does OBSERVE-1 mean what we said? | **No** | demos with *wrong answers* score 0.963 / 0.967 / 1.000 |
| Is the sample-efficiency advantage real? | **Yes** | matched-prior repetition at k=8: **0.003** |
| Did it reproduce training text verbatim? | **No** | probe: train token_acc 0.0156 vs val 0.0219; exact 0/100 both |
| BPB, the plan's primary metric | train **1.1150**, val **1.0683** | 30 batches, byte-weighted |
| Does the cross-base 0.000 mean failure? | **No** | rescored in base 12: **1.000** on all 3 seeds |
| Was the fine-tune's collapse forgetting? | **Yes** | after k=8: easy+demos **0.03**, hard+demos **0.00** |
| Did the project run the program it registered? | **Only the baseline** | S1/S2 skipped, BLiMP missing, Stage A/B/C diverged — see §5 |
| Did H4 grow the prior? | **Operation yes, composition no** | in-dist **0.958–0.998**, retention **0.998–1.000**, k=6 **0.000–0.010** — see `H4_RESULT.md` |
| Did H5 grow the prior? | **Partially — real effect, gate not replicated** | k=6 **0.498/0.800/0.634** (H4: 0.000–0.010), demo dose-response on all seeds, growth gate ≥0.80 on **1/3** seeds — see `H5_RESULT.md` |
| Did H6 complete the ladder? | **Yes — all gates, 3/3 seeds** | exact-depth control k=6 **0.946/0.990/0.994**; ladder **0.977/0.644/0.003** at depth distance **0/1/2** — see `H6_RESULT.md` |
| What is the ladder's mechanism? | **Joint coverage of (run-length × carry-value) cells** | P0.3: removing carry-2 at fixed depth 3 zeroes exactly the carry-2 rows (0.000 ×3, +0.001 on all-1 rows); carry-2 enrichment at depth ≤2 is zero-sum (+0.154 / −0.111) — see `P0_RESULT.md` §5 |
| Is the k=0 floor a format artifact? | **No — refuted by P0.4** | with k=0 in-distribution, bare prompts score **0.034/0.046/0.096** vs one demo **0.610/0.736/0.784** at identical exposure — see `P0_RESULT.md` §6 |
| Was the ladder's d2 floor a budget artifact? | **No — `floor_survives`, 3/3** | H4 re-trained at 5,000 steps on unchanged data: k=6 **0.004/0.010/0.000**, paired vs 3,000-step **+0.001, p = 1.0**; common-row ladder **0.005/0.620/0.967** — see `P02_RESULT.md` |
| Does the demo block carry content or schema? | **Neither — layout plus base** | P0.5: values are free (±1/±7/±50 ≤0.2 pp, random ≤6.2), degenerate values fatal (−87.4); base-9 demos give 0.004–0.029 on queries with no `9` vs 0.45–0.64 with a `9`. **Its `lead_zero` headline (3 chars → 1 digit) is invalid — 132-token prompt vs 128 block** — see `P05_RESULT.md` §12 |
| Which layout variable binds? | **Demo answer-field width, per line; no positional component** | P0.5b: one leading `0` costs 0.2–87.0 pp by seed, two cost 0.0–87.0 at k ≤ 3; seed 7 ≤3.8 where 1337/2024 lose 38–87. `ans_w5` k-curve flat within 5.2 pp on 3/4 template-locked checkpoints. The decisive k=6 `ans_w6` cell is **void** (2 generation slots) — see `P05B_RESULT.md` |
| Is the binding an absolute offset or a per-line local rule? | **Per line — P0.5c** | With 16–48 tokens of headroom: `lead_zero` k=5 emits 4-char outputs 599–600/600 (its 1-char collapse was the cap); `ans_w6` k=5 emits 4-char 600/600 (its k=6 2-char collapse was the cap); width damage is flat k=4→k=5. The one +96 pp k-exception (h5·1337) is **already maximal at k=5**, answer start 102 — **not** a training-context boundary effect. See `P05C_RESULT.md` |
| Did the 3-operand CPT damage the old 2-operand task? | **Not broadly — but not uniformly either** | P0.6, 12 checkpoints × 16 cells × 300 fresh rows (57,600 gens): all 6 registered predictions PASS. k=0 floor still **exactly 0.0000** on all 9 arms; base sweep and carry strata unchanged; **wrong demos still cost nothing** (|Δ| ≤ 1.3 pp on 12/12). But `h4_cpt_s7` loses **19.0 pp at k=1** (p = 3.2e-12), `h6_cpt_s7` loses 6.3 pp (p = 0.032) — the family-mean criteria wash these out. See `P06_RESULT.md` |
| Is the d1 seed spread (0.498/0.800/0.634) CPT stochasticity? | **Mostly not — it is the starting checkpoint** | P0.7 blocked design (2nd CPT run per base, seed only): within-base SD **0.056** vs between-base SD **0.128** → registered verdict `mixed_undetermined`; the plan's "CPT stochasticity dominates" hypothesis is **not supported**. Blocks 1337/2024 reproduce to +3.4/−1.6 pp; block 7 moves **+13.2 pp** (p = 2.3e-11), ahead at every k. Excl. block 7, within SD = 0.0188. See `P07_RESULT.md` |
| Does the addition ladder's shape generalize to another operation family? | **Not evaluated — Phase 1 INCONCLUSIVE** | `P1_PREREG.json` written before any Phase-1 data/row/checkpoint; 12 arms = 4 subtraction curricula (incl. the **joint-coverage** arm `sub3v1`) × 3 NEW base checkpoints (911/5150/2718); vocabulary 19→20 by **appending** `−` at id 19; 5-character signed answer field. Two of three bases failed the registered post-resize bar (0.9000 / 0.8780 vs 0.95), so P1–P7 are **n/a** (1 valid base where the prereg needs ≥2). The gate is mis-calibrated against the six-base spread 0.8700–0.9967. Exploratory all-12-arm readout (out of criterion): shape **0/3**, confounded with two bases that never learned subtraction; on s911 ordering replicates 0.000 → 0.006 → 0.804 (d0 misses 0.90 by 9.6 pp) and joint coverage replicates 0.924 / 0.000. See `P1_RESULT.md` |
| Does capacity raise the middle rung (is d1 capacity-bound)? | **No — coverage-bound at 12.4M (registered)** | `P2_PREREG.json` (+A1–A4, all pre-read). 3 × 12.4M bases (7L/384d/6h, 15,000 steps, gate PASS 3/3: k8 1.000/0.922/1.000), d1/d0 arms 5,000 steps @ 75% replay, one-shot read 9 ckpts × 11 cells × 500 rows, hash-pinned checkpoints and read set, 3 aborted read attempts each before any scoring. **P1_capacity_d1 FAIL**: d1(k=6) = 0.000/0.002/0.000 (CI ≤ 0.0112) while the arms learn their own distribution to 0.88–0.97 → the curriculum is absorbed, the composition is not installed. **P2_d0_ceiling PASS** (0.948/0.966/0.984 ≈ the 3.2M 0.967), **P4 PASS** (wrong-answer demos cost ≤ 0.2 pp — answer-blind; zero demos collapse to 0.064–0.140 — operand-bound), **P5 PASS** (5/6 arms ≥ 0.95; s27182 h4 0.910), **P3_ordering FAIL** (d1 ≯ d2 anywhere; McNemar d1-vs-d2 p = 1.0, d0-vs-d1 p ≤ 1.6e−145) — the ladder collapsed to two rungs at 12.4M. The 44M Phase-2 arm is **not earned** (A1c: a token-matched 12M control at ~30,771 steps would be required first). Descriptive, recipes differ: the 3.2M middle rung (0.620) did not survive the recipe change. See `P2_RESULT.md` |
| Are we overfitting? | **The model: no. The narrative: yes.** | see §4 |

The result survived. The explanation did not. Those are different failures, and only
the second one is ours.

---

## 2. The theory, restated (v3)

The project's actual claim, separated from its marketing:

**T1. Competence lives in the weights as transformations, not as token strings.**
Repetition over `12+18=30`-shaped data extracts a *column operation*. The unit of
repetition is the transformation; the data decides which transformations exist.

**T2. A model fails exactly at the first composition its training distribution excludes.**
STRUCTURE-1: 0/1/2/3 chained carries → 1.000 / 1.000 / 0.290 / 0.000, breaking at
`carry_in=1 ∧ carry_out=1` — the only operation the distribution omitted. Same
architecture trained IID scores 1.000. The failure is data, not capacity.

**T3. Repetition is the only thing that expands the prior. It is slow and destructive.**
Arm A: ~1000 examples to reach 0.95; naive patching drops the old skill from 1.000 to
0.570. A 50/50 replay mix recovers both (0.940 / 0.980) at 900 steps.

**T4. Observation (in-context evidence) does not create transformations — it selects them.**
This is the corrected claim. See §6. The prior must already contain the transformation;
demos identify which one to apply and in what format. Arm C v1 already showed the
boundary: observation cannot invent a rule outside the prior (held-out base → 0.15-0.22).

**T5. Growth = offline prior expansion + deployment-time selection.**
No online weight updates. Versioned CPT with replay expands the prior; in-context
observation binds the new transformation to the task at hand.

Status:

| Claim | Status |
|---|---|
| T1 | supported at 3.2M synthetic |
| T2 | **proven**, 3 seeds, two formats; refined by the H4–H6 ladder — the hard boundary (distance 2) is total, the soft one (distance 1) is partial |
| T3 | **proven**, curve mapped |
| T4 | **supported, and now sharpened four times** — P0.4: the demo block is a *trigger* for a weight-installed circuit (bare prompts fail at 0.059 even when in-distribution; wrong demo answers cost ≤0.002). P0.5: what the trigger is made of is **layout plus digit vocabulary**, not values — ±1/±7/±50 ≤0.2 pp, random ≤6.2, and base-9 demos flip the base on queries that admit it. P0.5b: the binding layout variable is the **demo answer field's width, per line** (0–87 pp for +1 char by seed; seed 7 immune); its k-axis is majority-local, so an absolute-offset template is **not** established. "Selection, not teaching" → **template + base declaration, with the template constraint per line** |
| T5 | **tested end-to-end at 3.2M** — H4 (no growth at distance 2), H5 (partial at distance 1), H6 (solved at distance 0); P0.3 explains the distance axis as **joint coverage of (run-length × carry-value) cells**; P0.5 adds that the deployment-side trigger has its own format requirements; synthesis in `SYNTHESIS.md` |

---

## 3. Audit 1 — did the 44M model memorize?

`pretrain.py` never logged train loss, so this could not be answered from the run
itself. Measured after the fact on the final checkpoint (step 45,000):

| Sample region | Loss | Perplexity |
|---|---|---|
| train.bin, all 2B tokens | 3.6463 | 38.3 |
| train.bin, first 1B (edu region) | **3.5803** | 35.9 |
| val.bin (held-out docs) | **3.5610** | 35.2 |
| gap, matched region | **-0.019** | — |

Why the first row is *higher* than val: val is written from the first 5M tokens of the
stream, which are 100% FineWeb-Edu, while train.bin includes the noisier FineWeb mix at
the tail. Restricting train sampling to the first 1B tokens removes that mismatch, and
the gap collapses to -0.019.

Interpretation: with 34 tokens/param and only 74% of the corpus seen once, there is no
memorization signal. Negative gap means val is, if anything, slightly optimistic in the
model's favour — not the reverse.

**Caveat on the val split:** it is one narrow slice (the first ~5M tokens of shard 0),
not a random sample across shards. It is held out at the document level and is a valid
estimate for that slice; it is not a random sample of the whole corpus. A future run
should hold out documents at random positions, not the stream head.

### BPB — the plan's primary metric

The plan's headline metric was bits-per-byte, not token loss. Measured on the final
checkpoint (`eval/measure_bpb.py`, 30 batches, byte-weighted):

| Split | BPB | nats/token | bytes |
|---|---|---|---|
| train, first 1B (edu) | **1.1150** | 3.5760 | 1,136,053 |
| val | **1.0683** | 3.5515 | 1,177,594 |

Val BPB is again *lower* than train BPB, consistent with the negative loss gap. The
plan's 44M estimate was 1.25-1.5 BPB, explicitly marked ESTIMATE; 1.068 is better
than the estimate. Two explanations are live: the val slice is pure FineWeb-Edu and
easier than the estimate's basis, or the run simply beat the guess. The audit cannot
separate them, and it does not need to — an absolute BPB with no smaller model at
equal tokens is one point, not a scaling result. See §5, D4.

### Behavioral memorization probe

The loss gap is indirect. The direct test: 100 windows from train, 100 from val,
64 tokens of prompt, reproduce the next 32 (`eval/memorization_probe.py`).

| Split | token_acc | exact | CE (nats/tok) |
|---|---|---|---|
| train | **0.0156** | 0/100 | 3.7386 |
| val | **0.0219** | 0/100 | 3.8035 |

Train is not reproduced better than val — it is reproduced slightly *worse*. There is
no verbatim-memorization signature. Combined with the negative loss gap, the
"memorized the corpus" hypothesis fails both the indirect and the direct test.

---

## 4. Audit 2 — did we overfit the experiment?

Five specific ways the protocol drifted. All are normal in exploratory work; none are
acceptable in a claim.

1. **Arm C was redesigned after Arm C v1 failed.** v1 (held-out base) got 0.15-0.22 and
   was reported as a boundary result. v2 changed the task to "base 10 in training but
   capped" and passed. The passing task is the second design. That is adaptive, and it
   needs an independent replication.
2. **No content controls.** The published Arm C only varied `k`. It never varied *what
   the demos contained*. That is the control that decides between "teaching" and
   "selecting", and it was missing.
3. **The headline baseline was not matched.** Arm A fine-tuned a model that had never
   seen another base; Arm C used a model meta-trained across 15 bases. Different priors,
   different tasks. "100×" compared them anyway.
4. **Gates were written after the curve existed.** The "≤100 observations" bar was chosen
   once Arm A's 1000-example cost was known. A gate chosen after seeing the data is a
   description, not a test.
5. **n=3 seeds, one task family, one hyperparameter set per arm.** The seed agreement is
   real and reassuring, but it measures optimization stability, not construct validity.

None of this makes the numbers wrong. It makes the *sentence attached to the numbers*
wrong. That sentence is now corrected in §6.

---

## 5. Audit 3 — the plan and the record disagree

The recap above was written from artifacts. The planning documents describe a
different program. This is the direct answer to "if your theory says something
different from this recap, investigate it."

| Registered gate | What the plan required | What the record contains | Status |
|---|---|---|---|
| **S1 baseline** | 11.01M, 200M tokens, 3 seeds, BPB + BLiMP | no 11M run | **skipped** |
| **S2 baseline** | 25.57M, 500M tokens, 2 seeds, BPB + BLiMP | no 25M run | **skipped** |
| **S3 milestone** | 43.72M, **2B tokens, 2 seeds**, checkpoints at 880M / 1.5B / 2B | 43.72M, **1.47B tokens, 1 seed**, final checkpoint only | **partial** |
| **Scaling gate** | ΔBPB(S1-S2) ≥0.05 nats; ΔBPB(S2-S3) ≥0.03; paired bootstrap | no cross-size comparison | **not evaluable** |
| **BLiMP** | run at every size; ≥55-58% at S1, ≥60% at S2 | not run anywhere | **missing** |
| **Stage A tasks** | addition splits + symbolic 2-hop→3-hop + copy/reverse + mini-language | addition only | **partial** |
| **STRUCTURE-1** | 43.72M, **3 arms (plain, reverse, scratchpad)**, 3 seeds, kNN control, 4-digit OOD ≥50% | **3.2M, plain arm only**, 3 seeds; 4-digit OOD **0.000** | **registered test not administered; existing evidence negative** |
| **Stage B** | pattern-mechanism ablation, ≥10-point OOD gain with non-overlapping CIs | never run | **skipped** |
| **Stage C** | 3:1 Mamba-2 : local-attention hybrid, 10-25M, only if Stage B passes | label reassigned to the 44M Transformer | **relabeled** |

Four consequences, in order of severity.

**D1. The kill criterion's experiment was never run.** `DF_PBM_FEASIBILITY.md` §5
writes the gate for the **reverse arm** at **43.72M**: below 50% on digit-position
**or** below 10% on 4-digit OOD falsifies the strong claim. The project ran a
**3.2M plain arm**. Its 4-digit OOD score is **0.000** (0.010 at 4 carries) — below
the kill line, but on the wrong arm at the wrong scale. The honest statement is
neither "the gate fired" nor "the gate passed." It is: **the gate was never
administered, and the only evidence that exists points negative.** One criterion did
pass: on digit-position the same 3.2M arm beats 1-NN by **90.8 points** (1.000 vs
0.092), far over the 20-point bar. The failure is specifically composition (carry)
and length binding, not digit generalization. The plan's
follow-up rule is equally explicit: "If fail: no language/code claim is credible at
this scale." That rule applies to the compositional claim, not to the separate 44M
baseline track — but the record cannot use the baseline to rescue the claim.

**D2. Stage B — the actual architecture bet — was never run.** Stage B is the
pattern/role mechanism: one mechanism at a time on the Stage A winner, a
parameter-matched control, and a ≥10-point OOD gate. The record has no Stage B. A
plain 44M Transformer is the baseline, not the bet.

**D3. "Stage C" is a different experiment.** In the plan, Stage C is the 3:1
Mamba-2 : local-attention hybrid at 10-25M, gated on Stage B passing. In the record,
"Stage C" is the 44M Transformer LM. The label moved; the hybrid was never built.

**D4. The scaling ladder was skipped.** S1 and S2 do not exist, so the S3 run has no
baseline at equal tokens and no ΔBPB against a smaller model. The plan's own rule:
with one seed, never claim a win; require the effect to exceed twice the measured
seed σ. The record's "44M is the milestone" is a statement about one run, not about
scaling.

What survives: a reproducible from-scratch baseline (plan item 1), a genuine
data-distribution result (STRUCTURE-1, T2), and one solid behavioural result
(OBSERVE-1, correctly reinterpreted as selection). What does not survive: the
implication that the architecture program was tested. It was not.

---

## 6. The control that decides it

Same frozen checkpoints (3 seeds), same 300 held-out 3-carry queries, same 8 demos.
Only the demo *content* changes:

| Condition | s1337 | s2024 | s7 | What it means |
|---|---|---|---|---|
| correct demos, ≥2 carries | 0.967 | 0.973 | 1.000 | reproduces Arm C |
| demos capped at ≤1 carry | 0.937 | 0.993 | 1.000 | composition not shown → still works |
| **demos with wrong answers** | **0.963** | **0.967** | **1.000** | **answers are irrelevant** |
| base-12 demos, base-10 query | **1.000** | **1.000** | **1.000** | scored in base 12 — model follows the demos' base |
| demos with all-zero operands | 0.223 | 0.320 | 0.277 | operands carry the base signal; ~27% default remains |
| no demos | 0.000 | 0.000 | 0.000 | bare query is out of distribution |
| ≤1-carry queries, correct demos | 1.000 | 1.000 | 1.000 | skill intact |

Wrong-answer demos are as good as correct ones. The demos cannot be teaching the
arithmetic rule — their arithmetic is false. What they carry is **which base and which
answer format**; the carry algorithm is supplied by the prior, learned across the other
14 bases.

The zeros control sharpens this. With all-zero demos there is no base and no digit
information, and accuracy falls to **0.22-0.32**. So the demos' *operands* are doing
real selection work; the answer format alone is not enough. The residual ~27% is a
default behavior, not knowledge: the model trained only on demo-carrying prompts, so
when the demos carry nothing it falls back to something.

The cross-base row needed a correction. Read as base-10 output, 0.000 is guaranteed —
the target is the wrong base. Rescored against the base-12 sum of the same digit
strings, accuracy is **1.000 on all three seeds**. The model did not break; it read the
query in the demos' base and computed correctly. That is the strongest single piece of
evidence for base selection, and the original table mislabeled it as failure. Caveat:
base 12 is inside the 15-base training set, so this is selection of a known base, not
transfer to an unseen one. Arm C v1's held-out-base result (0.15-0.22) remains the
boundary.

This is not a small correction. It changes the claim from:

> "Observation learns a composition from 8 examples."

to:

> "Observation selects a composition the prior already contains. The demos identify the
> task; they do not teach the rule."

The second claim is consistent with Arm C v1's boundary, consistent with the wrong-answer
control, and still non-trivial: a frozen model can be switched to a new base with 1-8
examples and zero weight updates.

### Matched-prior repetition

To check whether the sample-efficiency advantage was an artifact of unmatched priors,
repetition was given the *same* meta-trained checkpoint:

| k | 1 | 3 | 8 | 100 | 1000 |
|---|---|---|---|---|---|
| repetition, matched prior | 0.000 | 0.000 | **0.003** | 0.067 | 0.603 |
| observation, same prior | 0.495 | 0.884 | **0.968** | — | — |

The advantage survives: at k=8, 0.968 vs 0.003. Repetition still needs ~1000 examples to
reach 0.60 — and the fine-tuned model loses the old skill. A four-cell test separates
forgetting from a prompt-format shift: after the same k=8 fine-tune, easy queries with
demos score **0.03**, easy queries bare **0.01**, hard queries **0.00** in both formats.
The format-shift hypothesis predicted easy+demos would stay near 1.0; it did not. This is
catastrophic forgetting, not a formatting artifact.

So both things are true:

- **The sample-efficiency gap is real** (selection is nearly free; gradient updates are not).
- **The mechanism is selection, not teaching** (wrong demos work).

The original write-up got the first right and the second wrong.

---

## 7. What this means for "learn and grow"

The corrected mechanism is *better* for the architecture than the original claim:

- A deployed model cannot learn new transformations from context. It can only select from
  what offline training put in the weights.
- Therefore growth is **versioned offline CPT**, not online updates. New transformations
  enter by repetition with replay; deployment binds them by observation.
- The replay result (50/50 recovers 0.940 / 0.980) is the growth recipe: expanding the
  prior does not have to destroy the old skill.
- Retrieval sits naturally here: facts are not transformations, and a 44M model has no
  capacity for them. Retrieval supplies content; observation selects the transformation
  that uses it.

This is the same conclusion as before, but now it rests on the right evidence.

H4 tested this directly (3-operand addition; full result in `H4_RESULT.md`). The result
splits the loop in half. Offline CPT **did** add the operation: in-distribution
**0.958–0.998** and retention **0.998–1.000**. But the held-out 3-carry composition
stayed at **0.000–0.010** at every k, and correct, wrong, capped, and zero demos were
indistinguishable. The prior must contain the composition **at the operation's carry
depth**, not just the operation. That is a sharper boundary than "selection, not
teaching," and it is the one the growth loop has to cross next.

H5 then tested whether *one carry below* suffices (`H5_RESULT.md`). CPT at ≤2 carries,
test at 3 carries, fresh rows. The 3-carry composition moved from H4's floor to
k=6 **0.498 / 0.800 / 0.634**, rising with the demo count on every seed, with k=0 at
0.000–0.002, wrong-answer demos within 0.006 of correct, and ≤2-carry demos as good as
3-carry demos. The demos do not need to *show* depth 3 — the model stretches a nearby
prior composition onto the query. The boundary is therefore: **the prior must be within
one carry of the target; exact depth is not required, but one-step extrapolation is
seed-dependent.** The registered growth gate (≥0.80 on ≥2/3 seeds) held on 1/3 — a
boundary pass on s2024 with CI [0.765, 0.835]. The missing rung is depth distance 0:
exact-depth CPT as a positive control.

H6 supplied that rung (`H6_RESULT.md`). CPT on the natural distribution (54% of
queries, 86% of demos at depth 3), test at exactly 3 carries on fresh rows, same three
seeds and budget. All gates passed on **3/3** seeds: k=6 **0.946 / 0.990 / 0.994**,
format validity **1.000**, retention **0.998**, and the selection signature intact
(wrong demos = correct, ≤2-carry demos = full, zeros collapse, k=0 ≈ 0). The
depth-distance ladder is monotone for every seed — **0.977 / 0.644 / 0.003** at
distance **0 / 1 / 2** — and it falsifies the "depth-3 is intrinsically hard" reading
of H5: the same seeds and budget that produced 0.50–0.80 at distance 1 produce
0.95+ at distance 0. The boundary is quantitative: **offline CPT must place the prior
within one carry of the deployment composition.**

---

## 8. The correct run (pre-registered)

Written **before** execution. If a generator or threshold changes, it becomes a new
experiment, not a rerun.

**H1 — selection.** On a task whose rule is already in the prior, demos with wrong
answers score within 5 points of demos with correct answers.
*Already observed (0.963 vs 0.967). Replicate on a fresh task family.*

**H2 — no invention.** On a task whose operation is absent from the prior, k=8 demos
score ≤10% exact. *Arm C v1 suggests yes (0.15-0.22); rerun with the new control design.*

**H3 — repetition cost, matched prior.** k=8 fine-tuning scores ≤10%; k=1000 scores ≥50%.
*Already observed (0.003 / 0.603). One seed; replicate.*

**H4 — growth loop (the actual test).** The target must be **outside the current
prior**, otherwise the gate is already satisfied and proves nothing. (3-carry base 10
is not a valid target: it already scores 0.968 with demos.) Two viable designs, both
using the existing infra:

- **3-operand addition** (`a+b+c=`), same characters. Stage 2 CPT on 3-operand sums with
  ≤1 carry; test 3-operand sums with 3 chained carries, k=0..6 demos. (Six is the
  context limit: a 3-digit 3-operand demo is 17 chars, so 7 demos plus the query
  exceed the model's 128-token block.)
- **Subtraction with borrowing**, one new token (`-`), so the embedding needs one row.
  Stage 2 CPT across bases with base 10 capped at 1 borrow; test base-10 3-borrow.

Protocol:
1. Stage 2 CPT on the existing meta-trained checkpoint, with 50% replay of the original
   distribution (the replay result says this preserves the old skill).
2. Test the held-out composition with k=0..8 demos, no weight updates.
3. Include the wrong-answer-demo control from §6.

| Outcome | Reading |
|---|---|
| base fails, k=0 fails, k=6 succeeds | **growth works**: CPT expanded the prior; observation selects it |
| base fails, k=0 and k=6 both succeed | CPT generalized the composition; observation is redundant here |
| base succeeds at k=6 | target was already in the prior; H4 is invalid |
| k=6 fails | prior expansion did not take — not evidence against the loop, but the CPT was too weak |

Gates: k=6 ≥ 0.80, k=0 ≤ 0.20, **pre-CPT base model at k=6 ≤ 0.20** (the task must be
outside the prior), wrong-answer demos **within 10 points of correct** (selection
ignores the answers; a collapse would mean the demos are teaching), in-distribution
3-operand ≤1 carry ≥0.80, and 2-operand 3-carry retention ≥0.80.

**Outcome (2026-11-14): the growth gate failed.** `H4_RESULT.md` records the 3-seed run:
in-distribution **0.958 / 0.998 / 0.998**, retention **0.998 / 0.998 / 1.000**, but
k=6 **0.000 / 0.010 / 0.000**. The `no_growth` branch fired: the composition did not
transfer, and the prior expansion was too narrow. The pilot-driven budget amendment
(lr 5e-4, 75% replay, 3,000 steps) is recorded in `H4_PREREG.json`; the held-out test was
not read before the budget was frozen. The next experiment is a graded-depth curriculum
(1- and 2-carry CPT, 3-carry test), which needs a new pre-registration.

**H5 outcome (2026-11-14): the graded-depth curriculum ran under `H5_PREREG.json`.**
CPT at ≤2 carries (5,000 steps after a recorded pilot amendment; the test was not read
before it), test at 3 carries on fresh seed-7331 rows. Result: k=6 **0.498 / 0.800 /
0.634** against H4's **0.000 / 0.010 / 0.000**, in-distribution **0.940–0.992**,
retention **0.992–1.000**. Every gate except growth and outside-prior passed on 3/3
seeds (outside-prior passed 2/3 — s1337's gain was 0.498, below the 0.60 line); the growth gate
(≥0.80) passed on **1/3**, so the replication rule failed. Neither the growth gate nor
the `no_growth` branch describes the data: the effect is real (dose-response on every
seed, demos that need not show depth 3) but seed-dependent. Full analysis and the
depth-distance ladder in `H5_RESULT.md`. Next: the exact-depth positive control (H6)
under a new pre-registration.

**H6 outcome (2026-11-14): the positive control passed, 3/3 seeds.** Under
`H6_PREREG.json` (pilot amendment recorded before the test read; the frozen 5,000-step
budget was never extended), CPT on the natural carry mix at ≤3 carries, test at exactly
3 carries on fresh seed-4242 rows. Result: k=6 **0.946 / 0.990 / 0.994** (ceiling gate
≥0.90 on every seed), in-distribution **0.906–0.992**, retention **0.998** on every
seed, format validity **1.000**, wrong-answer and capped-demo controls clean. The
depth-distance ladder — **0.003 / 0.644 / 0.977** at distance **2 / 1 / 0** on native
rows (0.003 / 0.619 / 0.964 on a common-row re-score, ordering intact) — is the
project's first quantitative regularity for prior expansion, and it completes
the H4→H5→H6 arc: the operation enters by CPT, one carry of slack degrades it
partially and seed-dependently, exact depth solves it, and in-context demos bind
format at every rung without ever teaching content. Full analysis in `H6_RESULT.md`.

H4 is the experiment the project actually needs. Everything before it established the
pieces; H4 is the loop. It requires a design choice (3-operand vs subtraction) and a
short CPT run, so it is the next phase, not a footnote to this audit.

**P0.3 outcome (2026-11-15): carry-state coverage is necessary; depth is necessary
in this setup but not cleanly isolated.** Under `P03_PREREG.json` (written before any
data was generated), Arm A (depth 3, carry-2 absent) and Arm B (depth ≤2, carry-2 at
40% of carried columns) were trained for 5,000 steps on 3 seeds and scored on fresh
base-10 all-3-carry rows (seed 31337). Arm A matched H6 on all-1 rows
(0.978/0.996/0.996 vs 0.974/1.000/1.000; mean difference **+0.001**) and scored
**0.000/0.000/0.000** on carry-2 rows — losing all 652 carry-2 rows across the three
seeds with **zero** discordant pairs in its favour. Arm B gained **+0.154** on
carry-2 rows over H5 (3/3) but lost **0.111** on all-1 rows (0/3): enriching one
cell of the prior reallocates capacity away from another. G1 **PASS** (+0.949, 3/3);
G3 **PASS** (+0.154, 3/3) with the collateral attached; G2 **FAIL on its competence
guard** (the comparison passed at +0.316, 3/3, p ≈ 0, but B reached only 0.675 on
the all-1 rows, not ≥0.80); G4/G5/S1/S2 **PASS**. The registered decision-tree label
is **`state_primary`**; `scripts/p03_analyze.py` emits
`joint_necessity_guard_failed` because the tree has no branch for "G2's threshold
passed, guard failed". Both labels are reported verbatim in `P0_RESULT.md` §5.7.
The demoted marginal gate |A−B| came out **−0.117** (1/3 positive) — inconclusive,
as the cell-level amendment predicted it could be.

**P0.4 outcome (2026-11-15): `binding_survives`, 3/3 seeds.** Under `P04_PREREG.json`
(written before any P0.4 data was generated; a pilot amendment recording the seed-1337
*val* read was written before the test read), the H6 curriculum was re-run with
k=0 in the CPT stream, 5,000 steps, 3 seeds, scored on fresh base-10 all-3-carry rows
(seed 31338). k=0 scored **0.034/0.046/0.096** against the 0.80 retirement threshold;
k=1 scored **0.610/0.736/0.784** against the 0.60 survival threshold; k=6 scored
**0.908/0.980/0.988** (no dilution); wrong-answer demos cost **≤0.002**; all-zero
demos collapsed to 0.060–0.202; in-distribution 0.904/0.960/0.974; retention
0.990/0.998/1.000; base 0.000/0.002/0.000. k=0 and k=1 had **identical training
exposure** (1/7 of the CPT stream each; the 75% replay stream contained no k=0 rows),
and the k=1 − k=0 paired difference was **+0.576/+0.690/+0.688** with McNemar
p ≈ 1e-90. Val-side diagnostics (exploratory, before the test read) ruled out
format OOD, exposure count, 2-operand fallback (0.3%), and base identifiability
(accuracy was *highest* in the most ambiguous bases). **The "k=0 is an
out-of-distribution artifact" explanation is retired**: k=0 was in-distribution by
construction and still failed. Full analysis in `P0_RESULT.md` §6.

**P0.2 outcome (2026-11-16): `floor_survives`, 3/3 seeds — the ladder is
budget-matched and its ordering is a confirmatory common-row result.** Under
`P02_PREREG.json` (two registered amendments before any data: fresh common-test
seed 20261117 replaces the burned 121212; all three H4-5k seeds trained up front
instead of sequentially), the H4 arm was re-trained at 5,000 steps on the
**unchanged** H4 data and the whole ladder — H4-3k, H4-5k, H5, H6, base, 15
checkpoints — was scored on the same fresh common rows. Doubling the budget moved
the d2 floor by **+0.001** at k=6 (paired McNemar **p = 1.0 at every k**); the
common-row ladder is **0.005 / 0.620 / 0.967** at d2 / d1 / d0 with both adjacent
pairs **3/3 seeds, p ≤ 4e-31**. The review's exploratory burned-seed re-score
(0.003 / 0.619 / 0.964) replicates within 0.013 per rung, and H5's ≥0.80 growth
gate is **confirmatorily failed** on fresh rows (max 0.778; mean 0.620, seed CI
[0.264, 0.976]). Full analysis in `P02_RESULT.md`.

**P0.5 outcome (2026-11-16): the demo block is a template plus a base
declaration.** Under `P05_PREREG.json` (two amendments before the read: a
degenerate pad control fixed; space-based schema conditions replaced after a
20-row smoke run established that the 19-symbol vocabulary has no space), 17
demo-block conditions were scored on 6 checkpoints × 600 fresh rows from each
family's own policy. **Answer axis:** ±1/±7/±50 = +0.0/+0.1/+0.2 pp, shuffled
+0.0, random −2.0 mean (worst −6.2), zeros **−87.4** with `0000` emitted 0/600
times (the circuit breaks without copying). **Schema axis:** `arity2` −71…−94 at
12-char lines but only −2…−20 once padded to 16 chars; `no_equals` catastrophic
on 4/6. **Base axis:** base-9 demos give **0.004–0.029** on queries with no
`9` and **0.45–0.64** on queries containing a `9` (which cannot be base 9), so
base is a token-vocabulary inference that the query can veto. Four of eight
registered predictions passed (P2, P4, P5, P7). **New:** seed 7 is 10–20× more
format-robust than seeds 1337/2024 in both families while paying the same base
cost — the same recipe admits a template matcher and a calculator.

**Correction to P0.5 (2026-11-16, after P0.5b): the `lead_zero` headline is
invalid.** The condition renders a **132-token prompt against the 128-token
block**; the evaluator keeps the last 128 tokens, so the input was truncated and
the answer began at the context limit. Its 0.000 / one-character outputs therefore
cannot be read as a demo-geometry decision. M2 is **void** (P0.5 has no valid null
control) and P6's first conjunct is **void**; the second conjunct **failed in the
opposite direction** from the hypothesis (arity2_w5 recovered 70–90 pp). Everything
else in the battery is unaffected — every other condition is ≤120 tokens. Full
correction in `P05_RESULT.md` §12.

**P0.5b outcome (2026-11-16): answer-field width is real; the k-axis is
majority-local; one cell is void.** Under `P05B_PREREG.json` (three amendments
before any row), 6 checkpoints × 14 cells × 600 fresh rows (seed 20261119, zero
overlap against 610,654 known triples) moved one geometry variable at a time.
`ans_w5` (one leading `0` in the demo answer, values unchanged, `=` fixed at 11)
costs **0.2–87.0 pp by seed**; `ans_w6` costs **0.0–87.0**; seed 7 loses **≤3.8**
where seeds 1337/2024 lose **38–87** — the two solution types replicate on a fresh
seed and a new manipulation. The `ans_w5` conditional penalty is **flat within
5.2 pp on 3/4 template-locked checkpoints**, with one +60.0 pp exception at k = 6
on h5·1337, whose answer then starts at token 120 (training max 118). **The k=6
`ans_w6` cell is void**: 126-token prompt, exactly 2 generation slots, and all six
checkpoints emit exactly 2 characters — the headroom, not a choice; the same
condition emits 4-char outputs at k ≤ 3. P1 is therefore unscorable. Registered
results: P2 FAIL 1/4, P3 FAIL 2/4 (descriptive 3/4 within 5.2 pp), P4 PASS 5/6,
P5 PASS 2/2, P6 descriptive 2/4. Full analysis in `P05B_RESULT.md`.

**P0.5c outcome (2026-11-16): both caps are confirmed; the boundary explanation is
falsified.** Under `P05C_PREREG.json` (no amendments), 6 checkpoints × 6 cells ×
600 fresh rows (seed 20261120, zero overlap against 615,454 known triples), every
prompt **≥16 tokens inside the block** (M4 PASS; prompt lengths 80/88/97/102/107/112
as registered; M1 min base 0.925; M2/M3 PASS). **P1 PASS 6/6**: `lead_zero` at
k = 5 emits 1-character outputs **0–1/600**, so P0.5's one-character collapse was
the context cap, not a geometry decision. **P2 PASS 6/6**: `ans_w6` at k = 5 emits
4-character outputs **600/600**, so P0.5b's k = 6 two-character collapse was also
the cap. **P3 PASS 3/4**: +2 chars is at least as damaging as +1 where there is
room (+64.8, +0.3, +35.3); the one failure is a floor interaction (h5·1337 `ans_w5`
already costs 90.2 of 94.0 available points). **P4 FAIL**: h5·1337's `ans_w5`
conditional penalty at k = 5 is **0.9610**, versus 0.9572 at k = 6 and 0.3569 at
k = 1 — the jump the previous document blamed on the answer starting at token 120
is already maximal at **token 102**, 12 tokens inside the training maximum, with
26 slots of headroom. The **boundary explanation is withdrawn**; what remains is a
checkpoint-specific threshold between k = 3 and k = 5. **P5 FAIL 2/4**: seed 7 is
immune (+0.2/−4.3), but only 1337 clears the 20-point bar (2024 at −8.2/−19.5).
Full analysis in `P05C_RESULT.md`.

**Correction to P0.5b (2026-11-16, after P0.5c): the h5·1337 k = 6 jump is not a
training-context boundary effect.** P0.5b §4.3, §7 and §8.2 said the +60-point
`ans_w5` conditional penalty at k = 6 was "at the edge of the trained context
(answer start 120 vs training max 118)". P0.5c measured the same checkpoint and
condition at k = 5: **0.9610** (k = 6: 0.9572; k = 1: 0.3569), with the answer
starting at token 102 and 26 generation slots free. The effect is a
checkpoint-specific k-threshold, not a position effect. The empirical exception
stands; the explanation does not. `SYNTHESIS.md` C1 and §5 are corrected too.

**P0.6 (2026-11-16) — the broad retention battery: all six registered predictions
PASS.** 12 checkpoints (3 pre-CPT OBSERVE-1 bases + 9 CPT arms) × 16 cells × 300
fresh rows (seed 20261121, zero overlap against 791,081 known 2-operand triples,
max prompt 112) = **57,600 greedy generations, 96 min GPU, $0**. Two amendments,
both registered before any row existed, both forced by *measured* exhaustion of
the fresh-pair supply: the base sweep switched to the natural pair mix, and base
3 was replaced by base 6 because **base 3's entire width-3 query space (729 of
729 pairs) was consumed by the original 200k-row multi-base training set** — a
300-row zero-reuse base-3 cell is mathematically impossible, not merely hard.
Results: P1 9/9 (k=8 delta +0.3…+4.0), P2 9/9 (**k=0 delta exactly 0.0000 on
all 9 arms and all 3 bases**), P3 3/3, P4 12/12 (base-sweep family-mean deltas
+0.0…+2.0), P5 12/12 (carry-stratum family-mean deltas +0.0…+6.3 — the 3-carry
stratum *gains*), P6 12/12 (**wrong-answer demos cost nothing**: |Δ| ≤ 1.3 pp on
every checkpoint; capped demos cost nothing either). **The disclosed exception:**
the family-mean criteria are not sensitive to a per-arm low-k loss, and one
exists — the four only statistically significant losses in the whole battery are
`h4_cpt_s7` at k=1 (**−19.0 pp**, McNemar p = 3.2e-12), k=2 (−8.0, p = 8.4e-6),
k=3 (−3.0, p = 0.0039) and `h6_cpt_s7` at k=1 (−6.3, p = 0.032). The 1337/2024
arms *gain* +8…+32 pp at k=1. So the prior single-cell claim "retention
0.998–1.000" was true but saturated; the corrected claim is **no broad
forgetting, plus one significant localized low-k loss on the seed-7 arms**.
Full analysis in `P06_RESULT.md`.

**P0.7 (2026-11-16) — the blocked-seed variance decomposition: the plan's
hypothesis is NOT supported.** Three new H5 CPT arms (seeds 9001/9002/9003 —
identical recipe, **only `--seed` differs**), one per base checkpoint, scored on
fresh common rows (seed 20261122, zero overlap against 595,455 train triples).
C1 3/3 arms valid, C2 3/3 the existing arms reproduce their historical k=6
within ±0.05 (+0.032 / +0.010 / −0.018), C3 zero overlap. **Within-base SD
0.056 vs between-base SD 0.128 (ratio 0.44) → registered verdict
`mixed_undetermined`.** The plan predicted within > 0.10 ("CPT stochasticity
dominates"); it is 0.056, so that hypothesis is **not supported** — and the
opposite reading is not supported either (0.056 > 0.05). Structurally the
decomposition is not uniform: blocks 1337 and 2024 reproduce to **+3.4 and −1.6
pp** (p = 0.060 / 0.332), while the **seed-7 block moves +13.2 pp** (p = 2.3e-11)
and is ahead at *every* k from 1 to 6 — a different model, not a noisier copy.
Excluding block 7 alone, the pooled within SD is 0.0188, below the 0.05
"base quality dominates" threshold. Signs are +/−/+, ruling out a systematic
run-order effect. The corrected record: **the d1 spread is mostly the starting
checkpoint, plus one unstable base checkpoint** — and the seed-7 base is the
same one P0.6 flagged as the only significant regression site. Full analysis in
`P07_RESULT.md`.

---

## 9. Record corrections

| Claim in the record | Corrected fact |
|---|---|
| "16k byte-level BPE" | **Character-level BPE**, `pre_tokenizer=None`, `byte_fallback=false`. Characters absent from the tokenizer sample are dropped at encode time. Acceptable for this English run; must be fixed before code/multilingual. |
| Double spaces are a model artifact | **Decode bug**, not the model. `decoder=None` made `tokenizers` join tokens with spaces. Fixed with a zero-op `Sequence` decoder; round-trip verified. |
| "Every prompt stayed on its subject" | **False.** Roman Empire → Jewish history; Moon landing → dinosaurs; ML → study advice. Local fluency is strong; global topic control is weak. |
| val_loss 3.52 validation | Fair for the edu slice; the split is the stream head, not a random sample. |
| Arm C "learns a composition from 8 demos" | **Selects** a composition from 8 demos. Wrong-answer demos score the same. |
| "100× sample efficiency" | The gap is real (0.968 vs 0.003 at k=8) but the comparison is now matched, and the mechanism is selection. |
| "Stage A passed / on track" | Stage A as registered (43.72M, plain/reverse/scratchpad, kNN control) was **never run**. The 3.2M plain arm scored 0.000 on 4-digit OOD, below the plan's own <10% kill line. |
| "Stage C is the 44M LM" | The plan's Stage C is the Mamba hybrid, gated on Stage B. Stage B was never run. The 44M LM is the S3 baseline. |
| "Cross-base 0.000: the base must match" | Scoring artifact. Against the base-12 target, **1.000** on all three seeds. |
| "Fine-tune collapse is partly a format shift" | **Real forgetting**: easy+demos 0.03 after k=8; the format-shift hypothesis predicted ~1.0. |
| k=0 is a clean "no observation" baseline | k=0 is **out of distribution**; the model trained only on demo-carrying prompts. It bounds the selection effect, not bare-prompt ability. |
| "44M is the milestone" | One seed, 1.47B of the planned 2B tokens, no S1/S2 baselines, no BLiMP. A baseline, not a scaling result. |
| "Every CPT run used 5,000 steps" | **H4 used 3,000**; only H5/H6 used 5,000. The ladder is not budget-matched. A 5,000-step H4 re-run is Phase 0 of the next plan. *(Resolved: P0.2 ran it — `floor_survives`, +0.001, p = 1.0.)* |
| "86.0% of demo lines are at depth 3" (H6) | **54.3% of demo lines** are depth 3; **86.0% of rows contain at least one** depth-3 demo. |
| "All gates except growth passed 3/3" (H5) | `outside_prior` passed **2/3** (s1337 0.498 < 0.60). |
| "The depth-distance law: 0.977 / 0.644 / 0.003" | Native-row numbers from three different test samples, three different depth mixtures, and non-matched budgets. Common-row re-score (exploratory, seed 987654): **0.964 / 0.619 / 0.003**, ordering intact; d1 seed-level 95% interval ≈ **[0.27, 1.02]**. A regularity in one family/scale; a carry-state coverage explanation is not excluded. |
| "H5 train had 8.4% carry-2 vs 19.7% at test" (review, 2026-11-15) | **Denominator error.** 8.5% is of *all* columns; as a fraction of *carried* columns (the test metric's denominator) H5 train is **14.9% pooled / 16.2% base-10**, vs 19.7% at test. The density deficit is 0.76–0.82×, not 0.43×. P0.3's Arm B therefore uses a 40% dose, not a test-like 20%. |
| "The 8.4% gap makes carry-state coverage the leading alternative" | Weakened by the correction above. P0.3 tests the strong version (zero carry-2 vs 40%), not a 1.2× density difference. |
| "k=0 is a clean 'no observation' baseline" (restated as "k=0 is a prompt-format artifact, so the k=0 floor proves nothing about binding") | **P0.4 refuted the artifact explanation.** With k=0 explicitly in the CPT stream (1/7 of rows, equal exposure to k=1, zero k=0 rows in replay), the bare prompt still scored 0.034/0.046/0.096 while one demo scored 0.610/0.736/0.784 (paired p ≈ 1e-90). The floor is a property of the learned circuit, not a format gap. |
| "Demos select a composition" / "selection, not teaching" | Refined by P0.4 to **retrieval of a fixed circuit**, then by P0.5/P0.5b to **template plus base declaration**, where the template constraint is **per line and non-positional** (P0.5c). P0.5: values are free (±1/±7/±50 ≤0.2 pp, shuffled +0.0, random ≤6.2), degenerate values fatal (−87.4, zero copying), arity nearly free at matched length, base inferred from digit vocabulary. P0.5b: demo answer-field width is the binding layout variable (0–87 pp for +1 char by seed). P0.5c: both cap cells emit full-length outputs with headroom, and width damage is flat k = 4→5. |
| "Demos never care about content" (2026-11-15 review: "random answers cost 17 points") | **The 17-point premise does not replicate.** P0.5 measures random answers at **−2.0 points mean, worst cell −6.2** (600 fresh rows, 6 checkpoints). What content *cannot* be is degenerate: all-zero demos cost **−87.4**. The correct sentence is "values need not be correct, but must be well-formed". |
| "Schema variables move accuracy > 20 points" (RESEARCH_PLAN P0.5 prediction) | **Only for base-9 demos (6/6).** Registered P1 **failed**: `ans_w3` 4/6, `no_equals` 4/6, `arity2` 4/6, `ans_w5` 2/6, `arity2_w5` 1/6. The schema effect is **bimodal by seed**: seed 7 loses 1–6 points where seeds 1337/2024 lose 71–94. |
| "A pad/space control can hold length fixed" (P0.5 amendment 2) | **Impossible in this vocabulary** (19 symbols, no space). `sch_lead_zero` (leading zeros, values unchanged) was the attempted inert control. **Its result is invalid:** the condition renders a **132-token prompt against the 128-token block**, so the input was truncated and the answer began at the context limit. M2 is **void**, not failed; P0.5 has no valid null control. A valid version is P0.5c's `lead_zero` at k = 5 (112 tokens, 16 slots). |
| `lead_zero` "geometry is the carrier: 3 chars → 1 correct digit" (P0.5 §6.4, C1, headline) | **WITHDRAWN.** Prompt **132 > 128** block; `idx[:, -block_size:]` dropped the first four characters and the answer began past the context limit. The measured 0.000 and one-character outputs describe the model at the window edge. Replacement reading: answer-field width is a valid per-line constraint (P0.5b: +1 char 0–87 pp, +2 chars 19–67 pp worse where headroom exists). The valid k = 5 re-run emits 4-character outputs 599–600/600 (P0.5c), so the collapse does not survive off the edge. |
| P0.5 P6 first conjunct ("`lead_zero` reproduces base within 3 points") | **VOID** — the condition is over the context block. P6 second conjunct **FAIL as registered**: `arity2_w5` recovered 70–90 pp, not ≤10, which is the §6.5 matched-length finding. |
| P0.5b `k6:ans_w6` ("+2 chars collapses all six to 0.000") | **VOID cell.** Prompt 126 tokens, **2 generation slots**; all six checkpoints emit exactly 2 characters, which is the headroom, not a decision. At k ≤ 3 the same condition emits 4-char outputs (4-digit fraction 0.958–0.998). P1 is unscorable; P2/P3 are decided on the valid `ans_w5` k-axis (majority-local). **P0.5c confirmed the cap**: the same condition at k = 5 (107 tokens, 21 slots) emits 4-char outputs 600/600 on all six. |
| P0.5b "h5·1337 k = 6 jump is the training-context boundary" (§4.3, §7, §8.2) | **WITHDRAWN.** P0.5c measured the same checkpoint and condition at k = 5: conditional penalty **0.9610** (k = 6: 0.9572; k = 1: 0.3569), with the answer starting at **token 102** — 12 tokens inside the training maximum — and 26 generation slots free. The effect is a checkpoint-specific k-threshold between k = 3 and k = 5, not a position effect. The empirical exception stands; the boundary explanation does not. |
| "The geometry axis moves three variables together, so the ladder will separate them" (P0.5 §10) | P0.5b held `=` at 11 and moved answer-field width alone. It separates **width** (real, dose-like, seed-split) from **absolute position**; P0.5c then closed the position question: width damage is flat k=4→k=5 and both "collapses" were generation caps, so the binding is **per line**, with no positional component measured. |
| `lead_zero` damage, post-correction | P0.5c's valid k = 5 version is **not inert**: −89.3 (h5·1337), −42.5 (h6·1337), −25.3/−23.3 (2024), ≈0 (seed 7). But it moves operand width, line length and `=` offset together, and never exceeds `ans_w6`'s damage; h6·1337 loses 42.5 to the 19-char `lead_zero` line but 89.2–89.5 to the shorter answer-width lines. |
| "Retention ≥0.99 throughout" (implied by the replay reads) | **P0.6 measured it broadly.** 12 checkpoints × 16 cells × 300 fresh rows (57,600 gens, zero overlap vs 791,081 known triples): all 6 registered predictions PASS. The k=0 floor is **exactly 0.0000** on all 9 arms and all 3 bases; the base sweep (6/7/12/16) and carry strata are unchanged (family-mean deltas +0.0…+2.0 and +0.0…+6.3); **wrong-answer demos still cost nothing** (|Δ| ≤ 1.3 pp on 12/12) and capped demos cost nothing either. **But "throughout" is too strong**: the family-mean criteria hide four significant losses — `h4_cpt_s7` at k=1 (**−19.0 pp**, p = 3.2e-12), k=2 (−8.0, p = 8.4e-6), k=3 (−3.0, p = 0.0039) and `h6_cpt_s7` at k=1 (−6.3, p = 0.032) — while the 1337/2024 arms *gain* +8…+32 pp at k=1. Corrected: **no broad forgetting; one significant localized low-k loss on the seed-7 arms.** See `P06_RESULT.md` |
| "The 0.50–0.80 d1 seed spread is CPT-run variance, not base-checkpoint quality" (RESEARCH_PLAN P0.7) | **NOT SUPPORTED.** P0.7's blocked design (a second CPT run per base, seed the only difference) gives within-base SD **0.056** vs between-base SD **0.128** → registered verdict `mixed_undetermined`. Two of three bases reproduce to **+3.4 and −1.6 pp** (p = 0.060 / 0.332); the **seed-7 block moves +13.2 pp** (p = 2.3e-11) and is ahead at every k from 1 to 6. Excluding that block, the pooled within SD is 0.0188 (below the 0.05 "base quality" threshold). Signs +/−/+ rule out a systematic run-order effect. Corrected: **the spread is mostly the starting checkpoint, plus one unstable base checkpoint** — the same seed-7 base that P0.6 flagged as the only significant regression site. See `P07_RESULT.md` |
| "The depth-distance ladder is the mechanism" | **P0.3 replaced it with a joint-coverage rule**: accuracy tracks coverage of (run-length × carry-value) cells. Removing carry-2 at fixed depth 3 zeroes exactly the carry-2 rows (0.000 ×3) while leaving all-1 rows at H6's level (+0.001). Enriching carry-2 at depth ≤2 is **zero-sum** (+0.154 on carry-2 rows, −0.111 on all-1 rows, 0/3 positive). |
| P0.3 registered verdict label | The `P03_PREREG.json` decision tree has **no branch** for "G2's threshold passed, its competence guard failed". The registered label **`state_primary`** is reported verbatim, alongside the analysis script's `joint_necessity_guard_failed`. The mismatch is disclosed in `P0_RESULT.md` §5.7, not silently resolved. |
| "The marginal \|A−B\| gate decides the mechanism" (RESEARCH_PLAN sketch) | Demoted to descriptive **before** the data existed (recorded in `P03_PREREG.json` → `amendments_from_plan`). Measured **−0.117** (1/3 positive) — inconclusive. The registered cell gates carried the result. |
| "A resized base that scores below 0.95 on addition k=8 has been damaged" (P1 post-resize gate) | **Mis-calibrated gate, not a defect.** The six known addition bases score **0.8700–0.9967** on 300 fresh rows (mean 0.9439), so a 0.95 bar voids about a third of legitimate draws by construction. In P1 it voided 2 of 3 (s5150 **0.9000**, s2718 **0.8780**; s911 0.9740), leaving 1 valid base where the prereg needs ≥2 → registered verdict **INCONCLUSIVE**. The resize itself measured neutral: **delta +0.0000 on all three bases** (pre = post on the same 500 rows), re-confirmed 2026-11-17 by `scripts/screen_bases.py` (`runs/base_screen.json`). Corrected gate, now implemented: `post ≥ pre − 0.01` on the same rows, `-` emission ≤ 0.5%, and the post score reported as a **covariate** — never a pass/fail bar. Under it, all three P1 bases are valid and the phase would have been evaluable (diagnostic only; P1's registered verdict stays INCONCLUSIVE). |
| P1 evaluator generation budget | Prereg registered **6** new characters; `eval/sub_eval.py` shipped with **8**. Changed to 6 **before any Phase-1 cell was scored** (the first eval JSON was written after the change). Not an amendment: 8 is strictly *stricter*, so the change can only make the read more permissive, and all 30 evals used 6. Logged in `P1_RESULT.md` §9 as a pre-read alignment. |
| P1 P7 ("`sub3` fails `indist`, so the operation never installed") | **Wrong reading.** `indist` (query ≤1 borrow, demos ≤1 borrow) is **in distribution for `sub1`** (0.958) and **out of distribution for `sub3`**, whose training rows have three borrowing columns **54%** of the time. The natural arm scores 0.204 on `indist` but **0.620** on the natural-mix cell; on `indist` it is 0/39 on 0-borrow and 102/461 on 1-borrow queries. P7 measures **demo-profile generalisation**, not operation installation. A future version must hold the arm's own demo profile fixed. |
| "Phase 1 replicated (or refuted) the subtraction ladder" | **Neither: not evaluated.** Registered verdict **INCONCLUSIVE** (1 valid base, 2 void). The exploratory all-12-arm readout (A6, **out of criterion**) gives P1 shape **0/3**: s911 0.000→0.006→**0.804** (ordering holds, d0 ceiling 9.6 pp short, CI [0.769, 0.839]), s5150 0.000→0.008→**0.008**, s2718 0.000→0.000→**0.026**. The exploratory failure is confounded with base quality — two bases never learned the task — and may never be quoted as a registered verdict. |
| "A read set on disk is a read set that passed its audit" | **False until 2026-11-17, and the gap was live.** `data/gen_p02_common.py` wrote every row file and `meta.json` **before** raising `AUDIT FAILED`, so a set that had failed its own freshness criterion existed on disk; and `scripts/run_p2.py` skipped regeneration whenever `meta.json` existed — it never read the audit. With the registered P2 seed 20261202 the generator found 3 real collisions (test_k2: 1, test_k4: 2 of 14,000 rows), so the first P2 launch would have **scored a failed-audit set** and reported it as the registered read. Caught before any model was scored. Fixed: the generator draws training triples first and **re-draws colliding rows** (query *and* demo triples) under the same registered seed; it writes **nothing** unless every audit passes; the runner regenerates unless `meta.json` exists **and** `audit.PASS is true`. 8 of 16,000 rows were re-drawn; the scored set has 0/16,000 query and 0/112,000 demo overlap. Registered as `P2_PREREG.json` amendment A2. |

---

## 10. Reproduce

```powershell
cd X:\Ai\df_lite

# 44M train/val gap
python eval/measure_gap.py `
  --ckpt kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt `
  --train_bin kaggle/out_data/pretrain_data/train.bin `
  --val_bin kaggle/out_data/pretrain_data/val.bin `
  --batches 40 --batch_size 8 --train_limit 1000000000

# demo-content controls (3 seeds)
python eval/observe1_controls.py --limit 300 `
  --ckpts s1337=kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
          s2024=kaggle/out_s2024/dflite/runs/observe1_xfer_s2024/ckpt.pt `
          s7=kaggle/out_s7/dflite/runs/observe1_xfer_s7/ckpt.pt `
  --out runs/observe1_controls.json

# matched-prior repetition
python eval/observe1_matched.py `
  --ckpt kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
  --ks 1 3 8 100 1000 --steps 300 --eval_limit 300 `
  --out runs/observe1_matched.json

# BPB (the plan's primary metric)
python eval/measure_bpb.py `
  --ckpt kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt `
  --train_bin kaggle/out_data/pretrain_data/train.bin `
  --val_bin kaggle/out_data/pretrain_data/val.bin `
  --tokenizer kaggle/out_data/pretrain_data/tokenizer.json --batches 30

# forgetting vs prompt-format shift
python eval/observe1_forgetting.py `
  --ckpt kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt --k 8 --steps 300

# verbatim memorization probe
python eval/memorization_probe.py `
  --ckpt kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt `
  --train_bin kaggle/out_data/pretrain_data/train.bin `
  --val_bin kaggle/out_data/pretrain_data/val.bin --n 100

# OBSERVE-1 data audit (leak check + test-pair overlap)
python scripts/audit_observe1_data.py --dir data/observe1_xfer

# tokenizer decode fix (idempotent; verifies round-trip before writing)
python scripts/fix_tokenizer_decode.py --in kaggle/out_data/pretrain_data/tokenizer.json --write

# P0.6 broad retention battery (rows -> eval -> analysis; ~96 min GPU, resumable)
python data/gen_p06_retention.py --out_dir data/p06_retention --seed 20261121
python scripts/run_p06_eval.py
python scripts/p06_analyze.py --eval_dir runs/p06_eval --out runs/p06_analysis.json

# P0.7 blocked-seed variance study (rows -> train+eval -> analysis; ~96 min GPU)
python data/gen_p02_common.py --out_dir data/p07_common --test_seed 20261122
python scripts/run_p07.py
python scripts/p07_analyze.py --eval_dir runs/p07_eval --out runs/p07_analysis.json
```
