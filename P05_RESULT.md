# P0.5 — demo schema and answer-perturbation battery (2026-11-16)

**Status: COMPLETE, with one condition retro-invalidated.**

> **Correction (2026-11-16, after P0.5b).** `sch_lead_zero` is a **132-token
> prompt against a 128-token block**. The input was truncated and the answer
> began at the context limit. The §6.4 mechanism claim, M2, P6's first conjunct,
> and the geometry headline in §9 are corrected in **§12**. The rest of the
> battery — values, zeros, arity, `no_equals`, base-9, the two solution types —
> stands unchanged.

Pre-registration: `P05_PREREG.json`, written before the battery rows were
generated and before any condition was scored. Two amendments were recorded in
that file **before the registered read** (§4 below). No gate: this is a
descriptive battery with eight registered predictions.

**Verdict in one line: the demo block is a template plus a base declaration —
its arithmetic values are nearly free (±1/±7/±50/shuffled all ≤0.2 points;
random ≤6.2), its layout is load-bearing (answer-field width and
arity-at-matched-length move accuracy by seed-split amounts), and its digit
vocabulary sets the base (base-9 demos: 0.004–0.029 on queries compatible with
base 9, 0.45–0.64 on queries containing a `9`).** Four of eight predictions
passed. The strongest claimed geometry signature (`sch_lead_zero`, the
19-character line) is a context-cap artifact and is withdrawn (§12); the schema
effect split the seeds into two solution types (§6.3).

---

## 1. Why this experiment exists

The record currently says the demo block is a *task specification, not content*.
That came from P0.4: demo arithmetic content was worth ≤0.002 (the +1
wrong-answer control) while the demo block's **presence** was worth +0.65. The
2026-11-15 review flagged the same claim from the other side: schema variables
(arity, answer width, the `=` character) are load-bearing, and an earlier probe
had random answers costing ~17 points. So the sentence was too broad — *content*
mattered at the random level — and too narrow — the +1 control was one point on
a curve that had never been traced.

P0.5 replaces that single control with a response curve on two axes and adds a
base-switch probe. It asks a sharper question than "does content matter":

> Does the demo block carry **arithmetic content** (the values) or **format**
> (arity, widths, separators, digit vocabulary)?

The dissociation test is the point. If ±1/±7 are nearly free while arity/width
are catastrophic, then "the demo block specifies the task, not the content"
becomes a measured statement about **schema** rather than a slogan.

## 2. Design

| Family | Row set | Policy | Own-policy ceiling (trainer read) |
|---|---|---|---|
| **H5** (d1) | `data/p05_schema/test_h5`, 600 rows | base 10, query and 6 demos with ≤2 carried columns (H5's curriculum) | 0.855 / 0.945 / 0.935 |
| **H6** (d0) | `data/p05_schema/test_h6`, 600 rows | base 10, natural ≤3 carries (uniform triples) | 0.850 / 0.905 / 0.945 |

Each family is scored on rows from **its own** in-distribution policy, so the
deltas start from a comparable ceiling instead of being compressed by H5's
out-of-distribution floor. All contrasts are within-family and within-row.

**Fixed demos.** Every condition rewrites the row's own demo triples in place —
the same six demo operands appear in every condition except three that must
change them by construction (`ans_random`, `base9_demos`, `sch_arity2`). The
query line and the target answer are byte-identical everywhere.

Protocol: greedy decode, ≤6 new tokens, stop at newline, exact 4-digit match.
Per-row vectors retained → every condition is paired with `demo_correct`.

## 3. The 17 conditions

| Axis | Condition | What changes in the demo block |
|---|---|---|
| baseline | `demo_correct` | nothing |
| answer | `ans_p1` / `ans_m1` | every demo answer ±1 |
| answer | `ans_p7` / `ans_m7` | every demo answer ±7 |
| answer | `ans_p50` | every demo answer +50 |
| answer | `ans_random` | uniform random 4-digit answer |
| answer | `ans_shuffled` | answer field from the same position in the next row |
| answer | `ans_zeros` | `000+000+000=0000` |
| schema | `sch_ans_w3` | answer field 3 digits (leading digit dropped) |
| schema | `sch_ans_w5` | answer field 5 digits (leading `0`) |
| schema | `sch_no_equals` | `=` deleted |
| schema | `sch_arity2` | 2-operand demo lines (12 chars) |
| schema | `sch_arity2_w5` | 2-operand demos at **exactly baseline length** (16 chars) |
| schema | `sch_scramble_lhs` | operands permuted, answer still correct |
| schema | `sch_lead_zero` | operands at width 4 (leading `0`), values unchanged (19 chars) |
| base | `base9_demos` | demo block in base 9, query stays base 10 |

61,200 generations total (17 × 600 × 6).

## 4. Two amendments, both before the read

1. **Degenerate null control.** As first written, `sch_pad` padded baseline lines
   *to baseline length* — byte-identical to the baseline, testing nothing. Fixed
   to a non-degenerate length control before any scoring.
2. **The vocabulary has no space.** The character vocabulary is exactly 19
   symbols: `0123456789ABCDEF`, `+`, `=`, `\n`. A 20-row smoke run crashed on
   `sch_no_equals` because the space substitution was impossible. So:
   - `sch_no_equals` → **deletion** of `=` (the literal "missing =" condition);
   - `sch_pad` → `sch_lead_zero`, an **intended-inert** +3-chars-per-demo control
     (operands at width 4, values unchanged; later found to exceed the context
     block — §12);
   - `sch_arity2_pad` → `sch_arity2_w5`, a **length-matched** arity control
     (2-operand lines padded by leading zeros to exactly 16 chars).

   Both replacements are stricter than the originals: they keep the arithmetic
   content fixed while moving length, which a space pad could not do in this
   vocabulary. The smoke read (20 rows, `h5_s1337`, conditions up to
   `sch_ans_w5`) is disclosed and excluded from every table.

## 5. Registered predictions

| # | Prediction | Threshold |
|---|---|---|
| P1 | schema conditions move a lot | each of the 6 schema conditions moves > 20 points on ≥5/6 checkpoints |
| P2 | small arithmetic perturbations are nearly free | each of ±1/±7 moves < 5 points on ≥5/6 |
| P3 | random answers are intermediate | `ans_random` Δ ∈ [−25, −10] points on ≥5/6 |
| P4 | zeros collapse the task | `ans_zeros` ≤ 0.25 on all 6 |
| P5 | **dissociation** | mean \|Δ\| over schema ≥ 4× mean \|Δ\| over ±1/±7 |
| P6 | length is not the carrier | `sch_lead_zero` inert (±3 pts) on ≥5/6 **and** arity survives at matched length on ≥5/6 |
| P7 | operand order is free | `sch_scramble_lhs` < 10 points on ≥5/6 |
| P8 | base-9 vocabulary | descriptive, stratified by query digit 9 |

## 6. Results

### 6.1 Every cell

Exact match, 600 fresh rows per family, 6 demos, base 10. Each checkpoint is
scored on rows drawn from its own curriculum's policy. † = invalid cell
(prompt exceeded the 128-token block; see §6.4 and §12).

| Condition | h5·1337 | h5·2024 | h5·7 | h6·1337 | h6·2024 | h6·7 | Δ mean (pp) | Δ range (pp) |
|---|---|---|---|---|---|---|---|---|
| `demo_correct` | 0.9483 | **0.9917** | 0.9850 | 0.8933 | 0.9617 | **0.9883** | — | — |
| `ans_p1` | 0.9483 | 0.9917 | 0.9867 | 0.8933 | 0.9600 | 0.9850 | −0.1 | [−0.3, +0.2] |
| `ans_m1` | 0.9483 | 0.9917 | 0.9850 | 0.8950 | 0.9617 | 0.9867 | +0.0 | [−0.2, +0.2] |
| `ans_p7` | 0.9467 | 0.9900 | 0.9867 | 0.9000 | 0.9633 | 0.9883 | +0.1 | [−0.2, +0.7] |
| `ans_m7` | 0.9450 | 0.9933 | 0.9850 | 0.9050 | 0.9617 | 0.9867 | +0.1 | [−0.3, +1.2] |
| `ans_p50` | 0.9517 | 0.9917 | 0.9867 | 0.9017 | 0.9617 | 0.9883 | +0.2 | [+0.0, +0.8] |
| `ans_random` | 0.9250 | 0.9583 | 0.9867 | 0.8317 | 0.9567 | 0.9883 | −2.0 | [−6.2, +0.2] |
| `ans_shuffled` | 0.9450 | 0.9917 | 0.9850 | 0.8950 | 0.9650 | 0.9883 | +0.0 | [−0.3, +0.3] |
| `ans_zeros` | **0.0550** | **0.1083** | **0.0700** | **0.0400** | **0.1517** | **0.0967** | **−87.4** | [−91.5, −81.0] |
| `sch_ans_w3` | 0.7750 | 0.5500 | 0.7267 | **0.0500** | 0.4867 | 0.9417 | −37.3 | [−84.3, −4.7] |
| `sch_ans_w5` | **0.0483** | 0.8900 | 0.9850 | **0.0167** | 0.7700 | 0.9467 | −35.2 | [−90.0, 0.0] |
| `sch_no_equals` | **0.0067** | **0.0900** | 0.9750 | **0.0000** | **0.1133** | 0.9333 | −60.8 | [−94.2, −1.0] |
| `sch_arity2` | **0.0117** | **0.2017** | 0.9733 | **0.1817** | **0.1867** | 0.9733 | −54.0 | [−93.7, −1.2] |
| `sch_arity2_w5` | 0.9067 | 0.9100 | 0.9767 | 0.8750 | 0.7583 | 0.9867 | −5.9 | [−20.3, −0.2] |
| `sch_scramble_lhs` | 0.9533 | 0.9933 | 0.9850 | 0.8950 | 0.9633 | 0.9900 | +0.2 | [+0.0, +0.5] |
| `sch_lead_zero` † | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **−96.1** | [−99.2, −89.3] |
| `base9_demos` | 0.3150 | 0.2883 | 0.2733 | 0.2650 | 0.3333 | 0.3083 | −66.4 | [−71.2, −62.8] |

Family means and the exact McNemar counts per cell are in
`runs/p05_analysis.json`.

### 6.2 The answer axis: arithmetic content is nearly free

Every value perturbation that preserves the *shape* of the demo block moves
almost nothing:

- **±1: 0.0 points. ±7: 0.1 points. ±50: +0.2 points.** Worst cell in the whole
  answer ladder is `ans_random` on `h6_s1337`, **−6.2 points** (b=18, c=55,
  p=1.7e-05); on the other five checkpoints random answers cost 0.0–3.3 points.
- **Shuffled answers: +0.0 points** — replacing each demo answer with another
  row's correct answer is invisible.
- **All zeros: −87.4 points** (0.040–0.152 remaining; b=0–4, c=487–550,
  p ≤ 1e-144). This is the exception that matters: the model never emits `0000`
  (0/600 on all six), it still *tries* to add, and fails.

So the demo values need to be **non-degenerate**, not **correct**. A wrong answer
is free; a degenerate one is fatal. That is a sharper statement than either
"content matters" or "content is ignored".

### 6.3 The schema axis: not one effect, but two solutions

The registered schema conditions do **not** move uniformly. They split the six
checkpoints into two groups:

| Checkpoint | baseline | `arity2` | `no_equals` | `ans_w5` | robustness index* |
|---|---|---|---|---|---|
| h5·1337 | 0.9483 | 0.0117 | 0.0067 | 0.0483 | 59.9 pp |
| h5·2024 | 0.9917 | 0.2017 | 0.0900 | 0.8900 | 46.4 pp |
| **h5·7** | 0.9850 | **0.9733** | **0.9750** | **0.9850** | **5.8 pp** |
| h6·1337 | 0.8933 | 0.1817 | 0.0000 | 0.0167 | 66.9 pp |
| h6·2024 | 0.9617 | 0.1867 | 0.1133 | 0.7700 | 49.9 pp |
| **h6·7** | 0.9883 | **0.9733** | **0.9333** | **0.9467** | **3.2 pp** |

\* mean |Δ| over `ans_w3`, `ans_w5`, `no_equals`, `arity2`, `arity2_w5`.

**Seed 7 is an order of magnitude more format-robust than the other two bases, in
both independent CPT runs.** On `no_equals`, `arity2` and `ans_w5`, h5·7 loses
**1.0–1.2 points** where h5·1337 loses **90–94**; h6·7 loses **1.5–5.5** where
h6·1337 loses **71–89**. The one format change s7 still pays for is `ans_w3`
(−25.8 on h5, −4.7 on h6 — against −17.3/−84.3 for the other two), so its
robustness is to line length and separator position, not to a short answer field.
The ceiling confound is ruled out: h5·2024 has the *highest* baseline (0.9917) and
loses 79 points, while h5·7 at 0.9850 loses 1.2. Room to fall is not what
separates them.

The same recipe therefore admits at least two solution types:

- a **geometry-locked template matcher** (s1337, and s2024 more weakly) whose
  in-context behaviour depends on the demo block's exact layout, and
- a **format-tolerant calculator** (s7) that keeps computing when the layout
  changes.

Both pass the ladder. Which one you get is seed luck, and this is the first
measurement in this project that separates them.

### 6.4 `lead_zero`: invalid — the condition exceeded the context block

> **Corrected 2026-11-16, after P0.5b.** This section originally read this cell
> as a length decision: every checkpoint emitted one character, so the
> answer-length decision was said to be read off the demo geometry. The cell is
> **invalid**. The audit and the replacement reading are in §12.

`sch_lead_zero` — operands at width 4 with a leading `0`, values unchanged —
renders a **132-token prompt**. The model's block is 128. The evaluator keeps
the last 128 tokens (`idx[:, -block_size:]`), so the first four characters were
dropped and the answer began at/past the context limit. The measured numbers are
real, but they describe the model at the window edge:

| Checkpoint | outputs with length ≠ 1 | output == correct first digit |
|---|---|---|
| h5·1337 | 0/600 | 587/600 |
| h5·2024 | 0/600 | 599/600 |
| h5·7 | 0/600 | 598/600 |
| h6·1337 | 0/600 | 483/600 |
| h6·2024 | 0/600 | 596/600 |
| h6·7 | 0/600 | 595/600 |

They cannot be used as evidence that demo geometry sets answer length. The cell
is excluded from every mechanism claim, and M2 is void (§7). P0.5b reproduces
the failure mode of this audit in a *valid* cell: its `ans_w6` at k = 6 is a
126-token prompt with exactly two generation slots, and all six checkpoints emit
exactly two characters — the headroom, not a choice (`P05B_RESULT.md` §3).

### 6.5 Arity at matched length is nearly free

`sch_arity2` (2-operand demos, 12-char lines) costs 54 points on average — but it
is a *length* effect, not an arity effect. Rendering the same 2-operand demos at
**exactly baseline line length** (16 chars, `sch_arity2_w5`) recovers almost all
of it:

| | h5·1337 | h5·2024 | h5·7 | h6·1337 | h6·2024 | h6·7 |
|---|---|---|---|---|---|---|
| `arity2` | 0.0117 | 0.2017 | 0.9733 | 0.1817 | 0.1867 | 0.9733 |
| `arity2_w5` | 0.9067 | 0.9100 | 0.9767 | 0.8750 | 0.7583 | 0.9867 |
| recovery (pp) | **+89.5** | **+70.8** | +0.3 | **+69.3** | **+57.2** | +1.3 |

For the four template-locked checkpoints, an arity conflict costs 71–94 points at
12 chars and 2–20 points at 16 chars. The model is matching a **positional
template**, not counting operands. At matched length it will happily accept
`00922+00671=1593` as a demo for a 3-operand query and still compute the query
correctly.

### 6.6 The base switch: vocabulary inference, with a query override

`base9_demos` costs 66.4 points on average (0.265–0.333 remaining) — and the
outputs stay 4-digit base-10 (100%), i.e. the model is **not** answering in base
9. Stratified by whether the query itself contains a `9`:

| Checkpoint | no `9` in query (n) | has `9` in query (n) | cost, no-9 | cost, has-9 |
|---|---|---|---|---|
| h5·1337 | 0.019 (315) | 0.642 (285) | −95.2 | −28.1 |
| h5·2024 | 0.029 (315) | 0.575 (285) | −96.5 | −41.4 |
| h5·7 | 0.025 (315) | 0.547 (285) | −97.1 | −42.4 |
| h6·1337 | 0.004 (252) | 0.454 (348) | −90.1 | −43.1 |
| h6·2024 | 0.004 (252) | 0.572 (348) | −95.6 | −39.1 |
| h6·7 | 0.008 (252) | 0.526 (348) | −98.8 | −45.7 |

The direction is the *opposite* of a nuisance: when the query is compatible with
base 9 (no `9` anywhere), accuracy collapses to 0.004–0.029; when the query
contains a `9` and therefore **cannot** be base 9, accuracy recovers to 0.45–0.64.
The demo block's digit vocabulary sets the base, and the query's own digits can
veto it. Base selection is a **token-vocabulary inference**, not an arithmetic
one — and it is the one "content-like" channel that is genuinely load-bearing.

Note this is also the one schema condition to which the format-tolerant s7 is
*not* robust: s7 pays −68 to −71 points, exactly like everyone else.

## 7. Controls

| Control | Definition | Result | Verdict |
|---|---|---|---|
| **M1 ceiling** | `demo_correct` ≥ 0.80 on every checkpoint | 0.8933 / 0.9483 / 0.9617 / 0.9850 / 0.9883 / 0.9917 | **PASS** 6/6 |
| **M2 null control** | `sch_lead_zero` within ±3 points on ≥4/6 | **132-token prompt vs 128-token block** | **VOID** |
| **M3 query preserved** | query line and target byte-identical in all 17 conditions | 600/600 in every condition, both families | **PASS** |

**M2 is void, not failed.** The registered null control was built to hold length
fixed; in this vocabulary it could not, and the condition it used exceeded the
context block. `sch_lead_zero` is excluded from P1's registered set (fixed in
advance) and now also from every mechanism reading. The honest statement is that
**P0.5 has no valid null control** — the only attempted inert length
manipulation was over the block. P0.5c supplies one at k = 5, where the same
19-character line leaves 16 slots (`P05B_RESULT.md` §9).

## 8. Registered predictions

| # | Prediction | Result | Verdict |
|---|---|---|---|
| **P1** | each of 6 schema conditions > 20 points on ≥5/6 | base9 6/6; w3 4/6; no_equals 4/6; arity2 4/6; w5 2/6; arity2_w5 1/6 | **FAIL** |
| **P2** | ±1/±7 < 5 points on ≥5/6 | +0.0, +0.0, +0.1, +0.1 mean; max \|Δ\| 1.2 pp | **PASS** 6/6 |
| **P3** | random answers −10 to −25 points on ≥5/6 | −0.5 to −6.2 pp | **FAIL** 0/6 |
| **P4** | zeros ≤ 0.25 on all 6 | 0.040–0.152 | **PASS** 6/6 |
| **P5** | schema \|Δ\| ≥ 4× small-arithmetic \|Δ\| | 0.4328 vs 0.0017 = **250×** (270× excluding lead_zero/base9) | **PASS** |
| **P6** | lead_zero inert **and** arity survives at matched length | first conjunct **VOID** (context cap); second conjunct **FAIL** as registered — `arity2_w5` recovered 70–90 pp, not ≤10 | **VOID / FAIL** |
| **P7** | operand scramble < 10 points on ≥5/6 | +0.0 to +0.5 pp | **PASS** 6/6 |
| **P8** | base-9 stratified (descriptive) | cost −90 to −99 on no-9 queries vs −28 to −46 on has-9 | **observed, direction as hypothesised** |

**Four pass, two fail, one void, one descriptive — and the two failures are the
most informative results in the battery.** P1 failed because the schema effect is
not a uniform >20-point shift but a bimodal seed split (§6.3). P3 failed because
the plan's ~17-point random-answer premise does not replicate on this family
(measured −2.0 mean, worst −6.2). P6's first conjunct is void because its
"control" exceeded the block (§6.4); its second conjunct failed in the *opposite*
direction from the prereg's hypothesis — matched length rescued arity, which is
the §6.5 finding, not a length effect.

## 9. Verdict

**The demo block is a per-line template plus a base declaration — where
"per-line" means within a line, not an absolute offset across the block, and
P0.5c later confirmed the absence of a positional component. Its
arithmetic values are nearly free; its layout and digit vocabulary are not.**

Three statements, each backed by the cells above:

1. **Content is free if it is well-formed.** ±1/±7/±50/shuffled all cost ≤0.2
   points; random answers cost ≤6.2. Only degenerate content (`000`) breaks the
   circuit, and it breaks it without inducing copying (−87.4, never emits `0000`).
2. **Layout is load-bearing, but the strongest "length" signature is invalid.**
   Answer-field width is a valid seed-split constraint: P0.5b measures a
   5-digit demo answer field at **0.2–87.0** points of damage and a 6-digit field
   at **0.0–87.0**, depending on seed. Changing arity while holding line length
   costs 2–20 points instead of 71–94 (§6.5). The 19-character `lead_zero` cell
   that originally carried this claim is a context-cap artifact and is withdrawn
   (§6.4, §12).
3. **Base is a vocabulary inference.** Base-9 demos drive accuracy to 0.004–0.029
   on queries that are compatible with base 9, and only to 0.45–0.64 on queries
   that contain a `9` and cannot be base 9 (§6.6).

**The record change this forces.** `SYNTHESIS.md`'s C1 said the demo block is a
"schema-conditioned retrieval of a fixed circuit" and its arithmetic content "is
ignored". That is now too weak in one place and too strong in another: content is
ignored *for correct-shaped values* but fatal when degenerate, and the schema is
not a single variable but a geometry that one of the two solution types ignores
entirely.

**The new, unexpected result: two solution types from one recipe.** Seed 7 is
10–20× more format-robust than seeds 1337 and 2024 in both families (§6.3) — with
one exception, `ans_w3`, which it still pays for — while paying the same
base-switch cost as everyone. This is the first evidence in the project that the
same CPT distribution admits both a template-matcher and a calculator, and that
the ladder's seed variance may be sampling between them — though the H5 ladder
ordering (s2024 > s7) is a counterexample to a simple one-factor story, so that
link stays a hypothesis.

## 10. What this does not settle

- **Length vs. separator offset vs. operand width.** They move together in every
  condition here. P0.5b (`P05B_RESULT.md`) held `=` at 11 and moved the demo
  answer field only: +1 char is 0–87 points of damage depending on seed, +2 is
  19–67 points worse on the three checkpoints with headroom, and seed 7 is
  immune at k ≤ 3. That settles the width axis but **not** absolute position:
  the one cell designed to separate absolute from per-line local (`ans_w6` at
  k = 6) hit the 128-token generation ceiling and is void. P0.5c is the headroom
  controlled version.
- **Why seed 7 is robust.** Not a ceiling effect, not a family effect, not a
  base-switch effect. Whether it is optimisation luck or a genuinely different
  circuit needs a mechanism probe (attention to demo positions), not more arms.
- **Whether the template reading generalises beyond width-3 base-10.** All of
  this is one geometry. P0.6's base sweep will tell us whether the length
  sensitivity follows the base.
- **No claim about scale.** 3.2M params, one operation family, unchanged.

## 11. Artifacts and reproduce

| Artifact | Path |
|---|---|
| Pre-registration + 2 amendments | `P05_PREREG.json` |
| Battery rows (fresh, audit PASS) | `data/p05_schema` (seed 20261118) |
| Generator | `data/gen_p05_schema.py` |
| Evaluator | `eval/p05_schema_eval.py` |
| Raw results (6 checkpoints × 17 conditions) | `runs/p05_eval/*.json` |
| Analysis | `runs/p05_analysis.json` |
| Detail / failure-mode scripts | `scripts/p05_analyze.py`, `scripts/p05_detail.py`, `scripts/p05_failure_modes.py` |
| **§12 headroom audit** | `scripts/context_audit.py` (finds the 132-token `sch_lead_zero` prompt) |

```powershell
cd X:\Ai\df_lite
python data/gen_p05_schema.py --out_dir data/p05_schema --seed 20261118
python scripts/run_p05_eval.py
python scripts/p05_analyze.py --eval_dir runs/p05_eval --out runs/p05_analysis.json
python scripts/p05_detail.py
python scripts/p05_failure_modes.py
python scripts/context_audit.py
```

**Cost:** 6 checkpoints × 17 conditions × 600 rows = 61,200 greedy generations,
~50 min GPU, $0.

**Seeds burned by this experiment:** 20261118 (battery rows). Prior burns stand:
1337, 7331, 4242, 987654, 121212, 31337, 31338, 20261117.

---

## 12. Correction (2026-11-16, after P0.5b): the context ceiling

P0.5b's post-hoc headroom audit (M4) found that `sch_lead_zero` renders a
**132-token prompt** against the model's 128-token block. The evaluator keeps the
last 128 tokens (`idx[:, -block_size:]`), so the first four characters of the
prompt were dropped and the answer began at/past the context limit. The condition
is **invalid** for any mechanism claim.

### 12.1 The audit

| Condition | max prompt | headroom | status |
|---|---:|---:|---|
| `demo_correct`, all answer perturbations | 114 | 14 | valid |
| `sch_ans_w3` | 108 | 20 | valid |
| `sch_ans_w5` | 120 | 8 | valid |
| `sch_no_equals` | 108 | 20 | valid |
| `sch_arity2` | 90 | 38 | valid |
| `sch_arity2_w5` | 114 | 14 | valid |
| `sch_scramble_lhs` | 114 | 14 | valid |
| **`sch_lead_zero`** | **132** | **−4** | **INVALID** |
| `base9_demos` | 114 | 14 | valid |

Only one condition is affected. The rest of the battery is inside the block.

### 12.2 What changes

| Item | Was reported | Corrected status |
|---|---|---|
| §6.4 "universal break, length decision" | 0.000 on 6/6; 600/600 one-character outputs; correct first digit 483–599 | **INVALID** — prompt 132 > 128, input truncated, output at the window edge |
| M2 null control | FAIL 0/6, reclassified as a schema condition | **VOID** — P0.5 has no valid null control |
| P6 first conjunct (`lead_zero` inert) | FAIL 0/6 | **VOID** |
| P6 second conjunct (`arity2_w5` recovers ≤10 pp) | FAIL 2/6 | **FAIL as registered** — the data show a 57–90 pp recovery, i.e. the §6.5 finding |
| C1 "geometry is the carrier: 3 chars → 1 digit" | headline bullet | **WITHDRAWN** |
| "Two solution types from one recipe" | seed 7 10–20× more robust | **SURVIVES** — every cell it rests on has ≤120-token prompts |

### 12.3 What survives, unchanged

- Values are nearly free if well-formed: ±1/±7/±50/shuffled ≤0.2 points, random
  ≤6.2, on valid prompts.
- Degenerate values are fatal: zeros −87.4, and `0000` is emitted 0/600 times.
- Arity at matched line length is nearly free: −2…−20 points at 16 chars vs
  −71…−94 at 12.
- `no_equals` is catastrophic on 4/6 (valid 108-token prompts).
- Base is a digit-vocabulary inference: 0.004–0.029 on no-`9` queries vs
  0.45–0.64 on has-`9` queries.
- The two solution types: seed 7 is 10–20× more format-robust than 1337/2024 in
  both families, while paying the same base-switch cost.

### 12.4 The replacement reading

The valid geometry evidence is a **per-line** constraint: the demo answer field's
width and the demo line's arity/length matter, and they matter by different
amounts in the two solution types (P0.5b: +1 char 0–87 points, +2 chars 19–67
points worse on the checkpoints with headroom, seed 7 ≤3.8). What is **not**
established is that the model binds the answer to an absolute character offset
across the block. P0.5b's k-axis is majority-local (3/4 template-locked
checkpoints flat within 5.2 points) with one 60-point k = 6 exception at the
training-context boundary; the cell that would have decided it is void. That
question moves to P0.5c, with ≥16 tokens of headroom in every cell.

**Resolved by P0.5c (2026-11-16, `P05C_RESULT.md`):** the binding is **per line
with no positional component**. With 16–48 tokens of headroom, width damage is
flat from k = 4 to k = 5, both "collapse" cells emit full-length outputs once
uncapped (`lead_zero` 599–600/600 four-character, `ans_w6` 600/600), and the one
60-point exception is **not** a training-context boundary effect — it is already
maximal at k = 5, where the answer starts at token 102, 12 tokens inside the
training maximum. It is a checkpoint-specific k-threshold between k = 3 and
k = 5.
