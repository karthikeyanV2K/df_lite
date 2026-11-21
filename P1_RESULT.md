# P1 — Phase 1: the subtraction ladder (out-of-family replication of the ladder shape)

**Status: COMPLETE — registered verdict INCONCLUSIVE.** One of the three base
checkpoints passed the registered post-resize gate, and the pre-registration's
`P2_fails` precedent requires ≥2 for the ladder to be runnable, so **the seven
registered predictions were not evaluated**: they are neither confirmed nor
refuted. An **exploratory, out-of-criterion** readout over all 12 arms is
reported separately in §6.4 and may never be quoted as a registered result.
Pre-registration: `P1_PREREG.json`, written before any Phase-1 data was
generated, before any Phase-1 row was generated, and before any Phase-1
checkpoint was trained or scored. Six amendments (A1–A6) are recorded in the
prereg; A5/A6 were written before the read and govern the void handling.
**Kind:** train + eval. Three NEW OBSERVE-1 base checkpoints, one vocabulary
resize, four subtraction curricula, 12 CPT arms, one fresh test read.

> Every **registered** number in this file is produced by `scripts/p1_analyze.py`
> and rendered by `scripts/p1_tables.py` from `runs/p1_analysis.json`; the
> out-of-criterion diagnostics in §5 (dose) and §6.5 (error anatomy) are produced
> by `scripts/p1_diagnostics.py`. Nothing here is typed by hand.

---

## 1. Why this experiment exists

The addition ladder (d2 / d1 / d0 = 0.005 / 0.620 / 0.967 on common rows, P0.2)
is the only confirmatory test of a regularity that the project has. It is, so
far, a regularity **inside one operation family**, on one architecture, at one
scale, produced by one kind of curriculum. The plan's Phase 1 is the
out-of-family replication: does the same shape appear when the operation is
**subtraction**?

Subtraction is the right out-of-family partner for a specific reason: it has the
*same* digit-column structure and the *opposite* direction, and — because two
subtrahends are needed — a column can require a **borrow of 2**, exactly
mirroring the carry-2 discovery that P0.3 showed to be necessary. So the
addition ladder's mechanism (coverage of the joint (run-length × carry-value)
cells) has a direct translation into subtraction, and the translation can be
tested rather than asserted.

The question is not "are the constants the same?" — they need not be, and a
difference would be a result. The question is **does the shape replicate**:
d2 collapses, d1 is partial, d0 is near ceiling.

## 2. What was run

| | |
|---|---|
| **Task** | `x−y−z` in base B (B ∈ 3…16), operand width 3, one minuend and two subtrahends |
| **Answer format** | 5 characters: `[sign][d3][d2][d1][d0]`, sign ∈ {`0`, `−`}, magnitude zero-padded to 4 base-B digits |
| **Base checkpoints (3)** | `observe1_s{911,5150,2718}` — **new** OBSERVE-1 bases, the original recipe byte-for-byte (8,000 steps, lr 1e-3, warmup 300, batch 128, block 128, 4L/256d/4h, 3.22M params), each then **resized 19 → 20** by appending `−` at id 19 |
| **Curricula (4)** | `data/sub1_xfer` (≤1 borrowing column), `data/sub2_xfer` (≤2), `data/sub3_xfer` (natural, ≤3), `data/sub3v1_xfer` (**borrow count unrestricted, every borrow VALUE exactly 1** — the joint-coverage arm) |
| **Arms (12)** | `sub{1,2,3,3v1}_cpt_s{911,5150,2718}` — 5,000 steps each, 75% replay of `data/observe1_xfer`, lr 5e-4 cosine, warmup 100, batch 128, CPT seed = base seed |
| **Rows** | `data/sub_common` (seed **20261123**): base 10, every row's query and demos have all three columns borrowing, k = 0…6, 2,000 rows per k, first **500** scored. Plus `data/sub_common_d1` (seed **20261128**), the **demo-controlled** replication set |
| **Generation** | greedy, stop at newline, up to **6** new characters (the 5-character answer plus its newline); block 128; max prompt **120** (8 slots spare). The evaluator's default was 8 before the read; it was corrected to the registered 6 **before any Phase-1 cell was scored** — 8 would have been strictly stricter (a model that emits the right 5 characters and then fails to stop would be scored wrong), so this is a pre-read alignment, not an amendment. See §9 |
| **Cost** | see §8 — $0, local RTX 3050 only, no Kaggle session needed |

## 3. The measured design facts (all measured **before** registration)

1. **The final borrow is 2 in one row in six.** Under uniform (x, y, z) the
   borrow out of the most significant column is 0 / 1 / 2 with probability
   0.166 / 0.667 / 0.167 in base 10 (the same in bases 3 and 16). So |r| ≥ B³
   in **16.65%** of rows. A 4-character answer field would force |r| < B³ and
   **delete one row in six** — and would delete exactly the borrow-value-2 cell
   that the joint-coverage test needs. The field is therefore **5 characters**
   wide (`[sign][d3][d2][d1][d0]`).
2. **The layout cost of the extra character.** The demo line is 18 characters
   (addition's is 17), the query line 12 (addition's is 13), the k = 6 prompt
   **120** with **8** generation slots free against the 128-token block. k = 7
   does not fit — exactly as in the addition family, where k = 7 did not fit
   either.
3. **The vocabulary must grow by one token, and the growth must be an
   APPEND.** The 19 characters are stored sorted (`\n + 0…9 = A…F`); `−` is
   ASCII 45 and would sort into index 2, remapping every existing token id and
   invalidating every checkpoint in the project. `scripts/resize_vocab.py`
   appends `−` at **id 19** and leaves ids 0…18 untouched. The new embedding row
   is drawn from N(0, σ) with σ the per-element standard deviation of the
   *existing trained* embedding matrix, seeded and recorded; the tied head
   follows automatically because `lm_head.weight` **is** `tok_emb.weight`.
4. **The resize is harmless, and this was measured, not assumed.** On the
   existing s1337 base, the addition k = 8 score on the same 300 rows is
   **0.9533 before and 0.9533 after** the resize, and `−` is emitted 0/300
   times.

## 4. The three pre-row amendments (all in `P1_PREREG.json`)

| # | What | Why | Impact on the design |
|---|---|---|---|
| **A1** | The borrow depth is a **COUNT** of borrowing columns, not a contiguity requirement | the generator caps by the count (the exact mirror of `gen_h4.n_carries`) and the addition ladder it replicates is over that count | none: the rungs are still "all three columns borrow" / "two columns borrow" / "one column borrows" |
| **A2** | the four curriculum seeds are fixed here (20261124 / 20261125 / 20261126 / 20261127) | no seed may be chosen after seeing a result | none |
| **A3** | two **supplementary** readouts: a natural-mix in-distribution cell (`indist_nat`), and a **demo-controlled** common row set (`data/sub_common_d1`) | see below | no registered criterion changes; if the primary and the demo-controlled readouts disagree, the disagreement is reported |

**Why A3's demo-controlled row set exists (a measured nuisance, not a hunch).**
In the primary row set the demo borrow values are sampled freely. Measured on
the actual rows: only **~2%** of the k = 6 rows have all-1 demo borrow
profiles, so **~98%** of the borrow-1 *query* stratum carries at least one
borrow-2 *demo* — which is **out of distribution for the `sub3v1` arm**. That
would depress `sub3v1` on the borrow-1 stratum and could manufacture a false
negative for P5. The `data/sub_common_d1` row set fixes every demo borrow value
at exactly 1 while leaving every query borrow value free, so the query's borrow
value is the only thing that differs between the two strata. Both readings are
reported.

## 5. Manipulation checks

| # | Check | Measured | Verdict |
|---|---|---|---|
| **M0** | the three resized bases pass the registered post-resize gate (addition k = 8 ≥ 0.95) | **0.9740 / 0.9000 / 0.8780** — 1 of 3 | **FAIL** |
| **M1** | the vocabulary resize is append-only and harmless | `-` at **id 19**, appended, **not re-sorted**, forward pass ok; `-` emitted **0/500** on all three bases; `-` mean probability at the first answer token 2.19e-05 (s911) | PASS |
| **M1b** | void arms are trained, scored and reported | 8 void arms + 2 void bases present with metrics; **0** missing | PASS |
| **M1c** | no void arm leaks into the registered scope | registered scope = the 4 s911 arms; **0** leaks | PASS |
| **M2** | subtraction is outside the base prior | pre-CPT k = 6 exact **0.000 / 0.000 / 0.000** | PASS |
| **M3** | rows are fresh and structurally sound | generator audit PASS on both sets; cross-set k = 6 query overlap **0 / 500**; 400,214 and 422,214 forbidden triples rejected | PASS |
| **M4** | generation headroom | max prompt **120**, answer field 6 tokens, block 128, **8** slots free | PASS |
| **M5** | all 12 arms trained | step **4,999** on every arm; `h4_val_exact` and `replay_val_exact` recorded | PASS |
| **M5b** | the one-shot read is complete | primary and demo-controlled cells present for **15/15** checkpoints | PASS |
| **M6** | the demo nuisance is measurable and controlled | primary all-1-demo fraction **0.02**; demo-controlled **1.00**; borrow-1/borrow-2 query counts 263/237 and 256/244 | PASS |

**M0 is the whole reason this phase is INCONCLUSIVE, and it is a design fact,
not a subtraction fact.** The gate asks whether the resized base still does the
*old* task at 0.95, and the bases are ordinary draws from a distribution whose
spread is wider than that bar: on 300 fresh rows the six available addition
bases score **0.8700–0.9967** (mean **0.9439**), so **2 of 6** fall below 0.95.
A 0.95 threshold therefore voids about a third of legitimate bases by
construction, and it voided 2 of 3 here. `AUDIT.md` §9 records the corrected
gate (measure the resize *effect*, `post ≥ pre − 0.01`, and report base quality
as a covariate). All 12 arms were still trained and scored, so the read is
complete; it is simply not evaluable at the registered scope.

**M2** makes the void-arm failures interpretable: every base is at exactly
0.000 on three-borrow subtraction, so nothing about subtraction was in the
prior and no arm can be credited to it.

**M3** is checked twice — once by construction (`--forbid_from` rejects every
query triple used by any other row set) and once from the evaluator's own
`cell_rows` (the 500 primary k = 6 queries against the 500 demo-controlled
queries: **0** shared).

**M5's training-time validation is not the held-out read.** It is a different
mixture (k varies, caps differ), so these two numbers must not be read as
"validation vs test". Reported for completeness on the one valid base:

| arm (s911) | in-curriculum `h4_val_exact` | held-out k = 6 | why they differ |
|---|---|---|---|
| `sub1` | 0.895 | **0.000** | validation rows respect the ≤1-borrow cap; the held-out cell is all-3-borrow |
| `sub2` | 0.225 | **0.006** | same, at the ≤2 cap |
| `sub3` | 0.590 | **0.804** | the held-out cell is the arm's own best case (all-3-borrow, k = 6), enriched relative to training |
| `sub3v1` | 0.805 | **0.486** | the held-out **demos** carry borrow value 2, which this arm never saw (M6) |

**The curricula are dose-matched to the addition family.** Measured on the
generated training rows (100,000 each), the borrow-count mix is:

| curriculum | 0 borrows | 1 | 2 | 3 |
|---|---|---|---|---|
| `sub1` | 0.124 | 0.876 | — | — |
| `sub2` | 0.034 | 0.220 | 0.746 | — |
| `sub3` | 0.016 | 0.102 | 0.340 | **0.541** |
| `sub3v1` | 0.024 | 0.138 | 0.381 | 0.457 |
| addition `h4` (d2 rung) | 0.125 | 0.875 | — | — |
| addition `h6` (d0 rung) | 0.016 | 0.101 | 0.340 | 0.543 |

`sub1` matches `h4` and `sub3` matches `h6` to within 0.002. The subtraction
curricula are therefore not a different dose of the same idea — they are the
same dose, which is what makes the cross-family comparison in §6.2 legitimate.

One more measured property, because it bounds the format story: the leading
magnitude digit `d3` is non-zero (i.e. `|r| ≥ B³`) in **5.8%** of `sub1` rows,
**11.3%** of `sub2`, **16.8%** of `sub3` and **0.4%** of `sub3v1`. The `sub3`
figure reproduces the pre-registration's independently computed 16.65%
(uniform rows) to 0.2 pp. So `sub1`/`sub2` do *see* the 5-character field; the
d1 rung's failure in §6.2 is not a layout absence.

---

## 6. Results

### 6.1 The registered verdict: INCONCLUSIVE

| prediction | result at the registered scope | verdict |
|---|---|---|
| P1 shape | 0/1 seeds | **n/a** |
| P2 base outside prior | 1/1 bases | **n/a** |
| P3 k = 0 floor | 4/4 arms (bar 4 of 4 after A5 rescaling) | **n/a** |
| P4 controls | 4/4 arms (bar 3) | **n/a** |
| P5 joint coverage | first 1/1, second 1/1 | **n/a** |
| P5 demo-controlled | first 1/1, second 1/1 | **n/a** |
| P6 retention | 4/4 arms (bar 4) | **n/a** |
| P7 d0 on `indist` | 0/1 seeds | **n/a** |

**One base passed the gate where the pre-registration requires two.** The
registered P1–P7 criteria were therefore **not evaluated**: they are neither
confirmed nor refuted, and no number in this section may be reported as a
registered PASS or FAIL. `n/a` means *not evaluated*, not *failed*. The
rescaled arm bars (A5) are 4 / 3 / 4 of 4 for P3 / P4 / P6; the seed-count
threshold stays literal at 2 (A5 shrinks the denominator, not the count).

### 6.2 The one valid base, fully reported

Every statistic below is computed at the registered scope. It is one base, so
it is a measurement, not a verdict.

| rung | arm | k = 6 exact | 95% CI | paired vs the rung below |
|---|---|---|---|---|
| **d2** | `sub1_cpt_s911` | **0.000** | [0.000, 0.000] | — |
| **d1** | `sub2_cpt_s911` | **0.006** | [0.000, 0.013] | +0.006, McNemar b = 3, c = 0, **p = 0.25** |
| **d0** | `sub3_cpt_s911` | **0.804** | [0.769, 0.839] | +0.798, McNemar b = 400, c = 1, **p = 1.6e-118** |

- **The ordering holds** (0.000 < 0.006 < 0.804) and **the d2 floor holds**
  (0.000 ≤ 0.20). **The d0 ceiling does not**: 0.804 is **9.6 pp below** the
  0.90 floor, and its 95% CI [0.769, 0.839] lies entirely below it. So on this
  base, **two of the three registered conjuncts hold and the third fails**.
- **The d1 rung is not a rung.** +0.006 over d2, 3 discordant rows in its
  favour and 0 against (p = 0.25). In addition the same comparison is
  **0.620**. On this base, a two-borrow curriculum transfers nothing to the
  all-three-borrow composition — a **qualitative** family difference, not a
  constant that moved.
- **The natural curriculum is the whole effect**: +0.798 over d1, 400 rows
  gained against 1 lost.
- **The k-step replicates in shape.** `sub3` runs 0.008 / 0.668 / 0.750 /
  0.784 / 0.750 / 0.794 / 0.804 at k = 0…6: a **step at k = 1** (+66 pp) and
  then a slow crawl (+13.6 pp over five more demos), the same trigger-not-
  gradient shape as addition's C4.
- **Controls are intact on this base.** Wrong-answer demos move k = 6 by
  **−0.004**, capped demos by **−0.018**, all-zero demos cost **−75.8 pp**
  (0.046). k = 0 is 0.000–0.008 on all four arms; retention is
  **0.902–0.964**.

### 6.3 P5: joint coverage over the borrow VALUE, on the valid base

| row set | `sub3v1` b1 | `sub3v1` b2 | gap [95% CI, A4] | `sub3` b1 | `sub3` b2 | `sub3 − sub3v1` on b2 | discordant b/c |
|---|---|---|---|---|---|---|---|
| primary | **0.9240** | **0.0000** | **+0.9240** [+0.892, +0.956] | 0.9163 | 0.6793 | **+0.6793** | 161 / 0 |
| demo-controlled | **0.9375** | **0.0000** | **+0.9375** [+0.908, +0.967] | 0.8750 | 0.6230 | **+0.6230** | 152 / 0 |

- `sub3v1` — borrow **count** free, borrow **value** fixed at 1 — is within
  0.8 pp of the natural arm on borrow-1 queries (0.924 vs 0.916) and **exactly
  0/237** on borrow-2 queries. On those same rows the natural arm is at 0.679,
  and the discordant pairs are **161 to 0** (p = 6.8e-49). The natural arm's
  competence is not a different level; it is the *union* of two cells, one of
  which the restricted arm never installs.
- **The demo control was not needed but does replicate.** In the primary set
  only 2% of k = 6 rows have all-1 demo borrow profiles, so the borrow-1
  stratum carries borrow-2 demos — out of distribution for `sub3v1`. On the
  demo-controlled set the gap is **larger**, not smaller (0.9375 vs 0.924), so
  the primary gap is not a demo artifact. The A3 worry did not materialise.
- This is the subtraction translation of P0.3's rule: accuracy tracks coverage
  of the joint (borrow-count × borrow-**value**) cells, and enriching one cell
  does not buy the other.

### 6.4 The exploratory readout — OUT OF CRITERION, all 12 arms × 3 bases

> **This is not a registered verdict.** Amendment A6 adds it because the
> post-resize gate measures base quality rather than the property this
> experiment is about. It may never be reported as a registered result.

| prediction | exploratory result | verdict |
|---|---|---|
| P1 shape | **0/3 seeds** | FAIL |
| P2 base outside prior | 3/3 bases | PASS |
| P3 k = 0 floor | 12/12 arms (bar 10) | PASS |
| P4 controls | 12/12 arms (bar 9) | PASS |
| P5 joint coverage | first **2/3**, second **1/3** | FAIL |
| P5 demo-controlled | first 2/3, second 1/3 | FAIL |
| P6 retention | 12/12 arms, minimum **0.880** | PASS |
| P7 d0 on `indist` | **0/3 seeds** | FAIL |

Per-seed ladder at k = 6:

| seed | base addition k = 8 | d2 (`sub1`) | d1 (`sub2`) | d0 (`sub3`) | shape |
|---|---|---|---|---|---|
| 911 | 0.9740 | 0.000 | 0.006 | **0.804** | ordering yes, ceiling no |
| 5150 | 0.9000 | 0.000 | 0.008 | **0.008** | no |
| 2718 | 0.8780 | 0.000 | 0.000 | **0.026** | no |

**Why the exploratory shape fails, and what it does not mean.** Two of the
three bases did not learn the natural curriculum at all (`sub3` = 0.008 and
0.026, retention 0.880–1.000), so the only informative base is s911, which
reproduces the ordering and the d2 floor and misses the ceiling. The
exploratory FAIL is therefore **confounded with base quality** and cannot be
read as "subtraction does not have a ladder". The honest sentence is: *on the
one base that learned the operation, the ladder's ordering replicated and its
ceiling did not; the other two bases never reached the d0 rung.*

The same confound explains P5's 1/3 on the second conjunct: s2718's `sub3v1`
reached **0.882** on borrow-1 queries and 0.000 on borrow-2 (so its first
conjunct passes, gap +0.882), but its `sub3` barely learned (0.017 on b2), so
the second conjunct cannot pass. s5150's `sub3v1` never learned either
(0.030 on b1).

### 6.5 Error diagnostics — OUT OF CRITERION

Per-character accuracy of the 5-character field `[sign][d3][d2][d1][d0]` on
the valid base's k = 6 rows, and what the failures are:

| arm / cell | 5-char outputs | sign | d3 | d2 | d1 | d0 | wrong-row magnitude error |
|---|---|---|---|---|---|---|---|
| `sub3` k = 6 | **500/500** | 0.996 | 0.998 | 0.968 | **0.848** | 0.966 | 75 of 98 within 3–20 |
| `sub3` b1 | 263/263 | 0.996 | 1.000 | 0.981 | 0.924 | 0.996 | 19 of 22 within 3–20 |
| `sub3` b2 | 237/237 | 0.996 | 0.996 | 0.954 | **0.764** | 0.932 | 56 of 76 within 3–20 |
| `sub3v1` b1 | 263/263 | 0.996 | 1.000 | 0.989 | 0.928 | 0.996 | 18 of 20 within 3–20 |
| `sub3v1` b2 | 237/237 | 0.970 | **0.595** | **0.295** | 0.506 | 0.561 | 49 outputs contain a hex digit |

- **The format is installed, and the failures are arithmetic.** All 500 k = 6
  predictions on the natural arm are exactly 5 characters, the sign is right
  498 times, and 75 of the 98 errors are off by 3–20 in magnitude. This is a
  borrow-chain slip, not a format failure.
- **The slip localises at d1** (the middle of the chain: it receives a borrow
  from the units column and may lend one to the hundreds). d0 and d3 are
  ≈0.97–1.00; d1 is 0.848.
- **The borrow-2 cell fails differently**: on `sub3v1`'s b2 rows, d2 drops to
  0.295 and **49 of 237 outputs contain a hex letter** (`-0B4A`). The arm is
  not merely wrong there; it emits digits from the base-16 vocabulary on rows
  the demo block declares base 10. The natural arm does this once (1/237). A
  cell that was never trained does not degrade gracefully.
- The ≤2-borrow arms show a different signature: 21% (`sub1`) and 44%
  (`sub2`) of their k = 6 outputs are 3–4 characters, i.e. on out-of-curriculum
  rows they print the magnitude in canonical form and abandon the fixed-width
  field. Their positional profile is not reported because it is confounded by
  those length changes.

---

## 7. What this settles — and what it does not

**Settles (on the valid base, or structurally):**

1. **The resize is safe and cheap.** Appending one row at id 19 leaves
   addition at 0.9740 on s911 with `-` emitted 0/500 times. No re-sort, tied
   head, forward pass verified.
2. **The measurement chain is clean.** Fresh disjoint rows (overlap 0/500),
   a complete read (15/15 checkpoints), format installed (500/500 five-character
   outputs on the natural arm), controls intact (P3/P4/P6 all pass on 4/4
   valid arms), retention 0.902–0.964.
3. **The ladder's *ordering* replicates in subtraction; its *ceiling* does
   not, on one base.** 0.000 → 0.006 → 0.804 with the jump at d0 (p = 1.6e-118),
   against addition's 0.005 / 0.620 / 0.967.
4. **The d1 rung is qualitatively different across families.** Addition's
   two-carry curriculum recovers 0.620 of the three-carry composition;
   subtraction's two-borrow curriculum recovers **0.006** (0.008 and 0.000 on
   the other bases, none of which learned anything). With a dose-matched
   curriculum (§5), this is the sharpest family difference in the phase.
5. **Joint coverage translates from carries to borrows.** `sub3v1` is 0.924
   on borrow-1 queries and **exactly 0.000** on borrow-2, while the natural
   arm is 0.679 there; 161 discordant rows one way, 0 the other. It replicates
   on the demo-controlled set (0.9375 / 0.000). This is P0.3's rule in a second
   family, on one base.
6. **The registered post-resize gate is mis-calibrated**, and this phase is
   INCONCLUSIVE because of it. That is a methodological result with a concrete
   fix (the list at the end of this section).

**Does not settle:**

- **Whether the ladder shape replicates out of family.** The registered
  verdict is INCONCLUSIVE and stays INCONCLUSIVE. One valid base cannot carry
  a ≥2-of-3 criterion, and the exploratory 0/3 is confounded with two bases
  that never learned the task.
- **Whether the d0 shortfall (0.804 vs 0.967) is a subtraction property or a
  single checkpoint's property.** The comparison is dose-matched and
  row-matched, so it is a fair question, but n = 1.
- **Why subtraction's d1 transfer is ~0 while addition's is 0.62.** The
  leading-digit hypothesis is ruled out (§5: `sub2` sees `d3 ≠ 0` in 11.3% of
  rows); the remaining candidate is that the three-column borrow chain is a
  different composition from a three-column carry chain. Untested.
- **Whether P5's joint-coverage result holds across bases.** On s2718 the
  restricted arm does reach 0.882 on b1 and 0.000 on b2, which is consistent,
  but that base's natural arm is at 0.017, so the second conjunct is
  unmeasurable there.
- **Anything about scale, architecture, width, or natural language.** 3.2M
  params, 4 layers, 3-digit operands, one tokenizer, one operation pair.

**A correction to P7's interpretation (recorded in `AUDIT.md` §9).** P7's
`indist` cell (query ≤1 borrow, demos ≤1 borrow) is **in distribution for
`sub1`** (0.958) and **out of distribution for `sub3`**, whose training rows
have three borrowing columns 54% of the time. The natural arm scores 0.204
there but **0.620** on the natural-mix cell, and on `indist` it is 0/39 on
0-borrow queries and 102/461 on 1-borrow queries. So P7's failure measures
**demo-profile generalisation**, not "the operation was never installed".
A future version needs the natural arm's own demo profile held fixed.

**What changes before Phase 2:**

1. **Gate on the resize effect, not on base quality**: `post ≥ pre − 0.01` on
   the same rows, plus `-` emission ≤ 0.5%. Report the base's addition score
   as a covariate. **Implemented** in `scripts/resize_vocab.py` (new `gate_pre`
   and `effect` fields; the legacy absolute `gate_pass` is kept, unchanged, so
   every P1 report stays comparable) and `scripts/screen_bases.py`, which reads
   the reports and exits non-zero when fewer than `--min_valid` bases pass.
   **Retro-check (out of criterion, diagnostic only):** re-scoring the
   pre-resize checkpoints on the same 500 rows gives delta **+0.0000** for all
   three P1 bases (0.9740 / 0.9000 / 0.8780), so under the corrected gate the
   phase would have had **3 valid bases and been fully evaluable**
   (`runs/base_screen.json`). This does not turn P1 into a registered result;
   it confirms the gate, not the ladder.
2. **Screen bases before spending 3 hours of CPT**: train 3, keep all that
   pass the *effect* gate, and if fewer than 2 survive, stop and retrain
   rather than running a phase that cannot be evaluated. `screen_bases.py`
   is the stop/go check; it must run after resize and before the first arm.
3. **State the base-quality threshold in the prereg as a distribution
   statement** (e.g. "above the 10th percentile of the six known bases"),
   never as a round number that sits inside the observed spread.
4. **Give every "did the operation install?" cell an in-distribution
   control** at the arm's own demo profile.

---

## 8. Cost

| stage | what | wall time | hardware |
|---|---|---|---|
| data | 4 curricula + 2 common row sets (6 × `gen_sub` + `prepare`) | **~4.5 min** | CPU, 1 core |
| bases | 3 × 8,000 steps + 3 resize gates | **2,768 s (46 min)** | RTX 3050 6 GB |
| CPT | 12 arms × 5,000 steps | **10,431 s (2.90 h)** | RTX 3050 6 GB |
| eval | 15 checkpoints × 2 row sets = 30 runs, **111,120** greedy generations | **3,932 s (1.09 h)** | RTX 3050 6 GB |
| analysis | 30 JSONs → `runs/p1_analysis.json` | seconds | CPU |
| **total** | | **≈ 4.8 h compute** (wall clock 05:29 → 10:59, 5.5 h) | **$0** |

Per-arm CPT cost: 725–1,249 s, mean **869 s (14.5 min)**, with no curriculum
pattern in the three slow runs (1,142 / 1,249 / 1,126 s — machine load, not
row length). Eval throughput ≈ 28 generations/s. **No Kaggle session was
used**; every run is local and resumable. This is roughly half the plan's
7–8 GPU-hour estimate.

---

## 9. Reproducibility

- `python scripts/run_p1_bases.py` — the three base checkpoints + the resize and
  its gate (resumable; existing outputs are skipped)
- `python scripts/run_p1.py --stage data` — the four curricula and the two
  common row sets (resumable)
- `python scripts/run_p1.py --stage cpt` — the 12 CPT arms (resumable)
- `python scripts/run_p1.py --stage eval` — the one-shot common-row read
  (resumable; existing JSONs are skipped)
- `python scripts/p1_analyze.py --eval_dir runs/p1_eval --eval_dir_d1
  runs/p1_eval_d1 --out runs/p1_analysis.json` — every number
- `python scripts/p1_tables.py --analysis runs/p1_analysis.json` — the tables
  (add `--section digest` for the prose numbers)
- `python scripts/p1_diagnostics.py` — the out-of-criterion diagnostics (§5 dose
  table, §6.5 per-character profile, output lengths, hex emissions, `indist`
  decomposition); read-only
- `python scripts/_selftest_p1_analyze.py` — the analyzer's synthetic
  end-to-end test (**ALL CHECKS PASSED**), including the negative cases (P5
  must fail when the restricted arm is given the borrow-2 stratum; P2 must
  fail when the base knows subtraction; P4 must fail on 4/8) and the
  one-valid-base INCONCLUSIVE rule

Seeds: base seeds 911 / 5150 / 2718; curriculum seeds 20261124 / 20261125 /
20261126 / 20261127; common rows 20261123; demo-controlled rows 20261128;
CPT seed = base seed. Greedy decoding, so the read is deterministic given the
checkpoints.

**One pre-read alignment, recorded because it changed code after the prereg.**
The evaluator's `max_new` defaulted to **8** characters while the prereg
registered **6** (the 5-character answer plus its newline). It was changed to 6
**before any Phase-1 cell was scored**; the first eval JSON was written after
the change. This is not an amendment: 8 is strictly *stricter* (a model that
emits the correct 5 characters and then fails to stop would be scored wrong),
so the change can only make the read more permissive, and all 30 evals used 6.
`AUDIT.md` §9 records it.

**One integrity check that has teeth.** `scripts/p1_analyze.py` computes every
number from the 30 eval JSONs and writes `runs/p1_analysis.json`; `P1_RESULT.md`
quotes only that file (rendered by `scripts/p1_tables.py`). The analyzer's
selftest builds synthetic eval files with *known* accuracies and asserts each
registered verdict, including the INCONCLUSIVE path — so a logic error in the
read would have to fail a synthetic case first.

**Artifacts:** `P1_PREREG.json`, `data/gen_sub.py`, `scripts/resize_vocab.py`,
`scripts/run_p1_bases.py`, `scripts/run_p1.py`, `eval/sub_eval.py`,
`scripts/p1_analyze.py`, `scripts/p1_tables.py`, `scripts/p1_diagnostics.py`,
`scripts/screen_bases.py`, `scripts/_selftest_p1_analyze.py`,
`runs/p1_base_status.json`, `runs/base_screen.json`,
`runs/p1_eval/`, `runs/p1_eval_void/`, `runs/p1_eval_d1/`,
`runs/p1_eval_void_d1/`, `runs/p1_analysis.json`, `runs/p1_digest.txt`,
`runs/sub{1,2,3,3v1}_cpt_s{911,5150,2718}/ckpt.pt`.

---
