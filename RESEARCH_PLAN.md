# Next-phase research plan — post-review synthesis (2026-11-15)

**Inputs:** three parallel agents — a research strategist (R1–R7 proposals), a
statistical reviewer, a mechanism reviewer, plus an infrastructure survey.
**Rule:** every experiment below gets its own pre-registration before execution, a
one-shot read on fresh rows, and the same demo-content controls. Nothing here re-reads
an existing test as confirmation.

**Measured cost basis:** one 5,000-step CPT arm at 3.2M is **25–60 min** on the RTX
3050 (observed 0.27–0.66 s/step; the strategist's 3.5 h/arm estimate was 5–10× too
high). Eval is batch-1 and slow; batching it is item B7.

---

## 0. What the review changed

| Finding | Consequence |
|---|---|
| H4 used **3,000** steps, H5/H6 5,000 | The ladder was never budget-matched. Fix: P0.2. |
| Common-row re-score: d1 **0.619**, H5 gate **0/3** (s2024 0.776) | The 0.80 pass is a tie; report d1 as a distribution, not a constant. |
| 96% of H5 digit errors are exactly one unit short; 18–44% of errors are base-16 digit leakage | "Leaky middle carry" is the wrong mechanism. "Carry-in under-count + carry-value coverage" fits better. Fix: P0.3. |
| CPT never saw a k=0 prompt | k=0 (and part of k=1) is a format artifact, not clean selection evidence. Fix: P0.4. |
| Demo schema variables (arity, answer width, `=`) are load-bearing; random answers cost 17 points | **P0.5/P0.5b done — half right.** Base is load-bearing (base-9: 6/6, −63…−71 pp); answer-field width is load-bearing per line (P0.5b: +1 char 0–87 pp by seed); arity is nearly free at matched length. P0.5's `lead_zero` "line geometry" headline is **invalid** (132-token prompt vs 128 block). The 17-point random-answer premise **did not replicate** (−2.0 mean, worst −6.2). Phrase retired. |
| Base checkpoint and CPT seed are confounded; s1337 is the pilot | "Three seeds" is three bases × one run. Fix: P0.7. **P0.7 done:** within-base SD **0.056** vs between-base **0.128** → `mixed_undetermined`; the "CPT stochasticity" hypothesis is **not supported**; two of three bases reproduce to +3.4/−1.6 pp, the seed-7 block moves +13.2 pp. The **starting checkpoint** is the larger source of spread. |
| Retention is one ceiling test (base 0.958) | Can only detect drops >4 points. Fix: P0.6. **P0.6 done:** 12 checkpoints × 16 cells × 300 fresh rows; all 6 predictions PASS; the k=0 floor survives exactly (0.0000 on all 9 arms) and wrong demos still cost nothing — **but** four significant per-arm losses remain (all seed-7), so family-mean "no forgetting" claims are not safe. |
| 12–18 h of infra work separates the 44M checkpoint from any CPT/eval use | Phase 3 is gated on that work; no Kaggle run before it. |

---

## 1. Phase 0 — Harden and discriminate (≈12–22 GPU-h, local, one weekend)

The goal is not new science; it is to make the existing claims honest and to settle the
two live mechanism questions (depth vs coverage; binding vs format priming) before
spending on generality or scale.

### P0.1 — Record and gate ledger (done 2026-11-15, 0 GPU-h)
Corrections landed in `SYNTHESIS.md`, `AUDIT.md` §8–9, `H5_RESULT.md`, `H6_RESULT.md`.
Gate ledger rule from now on: report exact counts, 95% CIs, and **pass / inconclusive /
fail** (no binary pass on a value equal to the threshold).

### P0.2 — Budget-matched d2 + common-row re-score
**Hypothesis:** the d2 floor survives a 5,000-step budget, and the ladder ordering
survives a common test sample.
**Design:** (a) train H4 (≤1 carry) on seed 1337 for 5,000 steps — the exact H4 data,
frozen recipe; if the floor rises, run seeds 2024/7. (b) Generate a **fresh** common
test set (2,000 rows, seed 121212, all-3-carry base 10) and re-score all nine existing
checkpoints plus any new ones. Report paired bootstrap differences and McNemar by seed.
**Gates:** d2 at 5k ≤ 0.20 (floor survives) or > 0.50 (budget was the confound; restate
the ladder). Ordering d2 < d1 < d0 with paired p < 0.01.
**Cost:** 1–3 runs + ~1 h scoring. **Decision:** if the floor survives, the d2 rung is
clean and the *regularity* claim gains its missing control.

**Outcome (2026-11-16, under `P02_PREREG.json`): `floor_survives`, 3/3 seeds.**
Two registered amendments before any data: the common test seed became
**20261117** (121212 is burned), and all three H4-5k seeds trained up front
instead of sequentially (the budget is fixed regardless; a sequential trigger
risks a mid-experiment test peek). The H4 arm was re-trained at 5,000 steps on
the **unchanged** `data/h4_xfer`; pilot gates passed (in-dist 0.945/0.950/0.960,
replay 0.985/0.975/0.970). On the fresh common set (audit PASS, **zero** overlap
against all 595,455 CPT training triples): H4-5k k6 = **0.004/0.010/0.000**
(mean 0.0047) vs H4-3k 0.002/0.008/0.000 — paired budget effect **+0.001 at k=6,
p = 1.0 at every k**. Common-row ladder **0.005 / 0.620 / 0.967** at d2/d1/d0;
G_ordering **PASS** (both adjacent pairs 3/3 sign, 3/3 seeds p ≤ 4e-31). The
review's exploratory burned-seed re-score (0.003/0.619/0.964) replicates within
0.013 per rung. H5's ≥0.80 growth gate is **confirmatorily failed** on fresh
rows (max 0.778; mean 0.620, seed CI [0.264, 0.976]). Full write-up:
`P02_RESULT.md`.

### P0.3 — Carry-state factorial (the decisive mechanism test)
**Hypothesis:** accuracy is predicted by **coverage of per-column carry transitions**
(carry-in × carry-out ∈ {1,2}²), not by maximum carry depth.
**Arms** (3 seeds each, fresh test rows, same 5k recipe):
- **A — depth-3, carry-1 only:** 3-carry rows where every column's carry-out is 1
  (column sums 10–19 in base 10). Has the depth, lacks the 2-states.
- **B — depth ≤2, carry-2 enriched:** ≤2 carried columns, but carry value 2 at
  test-like density (≈20% of carried columns). Lacks the depth, has the states.
- **Reference:** H5 (0.62 common) and H6 (0.96 common).
**Predictions:** depth hypothesis → A > B (depth 3 is what matters). Coverage
hypothesis → B > A (the 2-states are what matters). Either ordering is decisive.
**Gates:** |A−B| ≥ 0.15 with non-overlapping seed-level CIs; all selection controls.
**Cost:** 6 runs ≈ 3–6 h + eval. **Why first:** it is the cheapest experiment that can
change the project's central mechanistic claim, and its result rewrites the engineering
rule ("match the depth" vs "cover the transition states").

**Registration update (2026-11-15, before any data was generated).** The binding
design is `P03_PREREG.json`. Three changes from this sketch, all recorded there:
(1) the marginal |A−B| gate is demoted to descriptive because a real interaction can
cancel it; the primary read is the **cell table** at k=6 stratified by the number of
carry-2 columns, with H5/H6 re-scored on the same fresh rows as reference corners.
(2) Arm B uses **40%** carry-2, not 20%: the review's "8.4% in H5" counted all columns;
like-for-like H5's base-10 rows already had 16.2%, so a 20% arm would be a 1.2× null.
(3) data and test seeds are fresh and disjoint from every burned seed.

**Outcome (2026-11-15, under `P03_PREREG.json`): carry-state coverage is necessary;
depth is necessary in this setup but not cleanly isolated.** Arm A (depth 3, no
carry-2) matched H6 on all-1 rows (+0.001, CI −0.009/+0.012) and scored
**0.000/0.000/0.000** on carry-2 rows — all 652 carry-2 rows lost across 3 seeds,
zero discordant pairs in A's favour (G1 **PASS**, +0.949, 3/3). Arm B (depth ≤2,
carry-2 at 40%) gained **+0.154** on carry-2 rows over H5 (G3 **PASS**, 3/3) and
**lost 0.111** on all-1 rows (0/3 positive) — the two factors compete for a fixed
prior budget. G2's comparison passed (+0.316, 3/3, p ≈ 0) but its competence guard
failed (B 0.675 on all-1 rows, not ≥0.80), so G2 is a **FAIL on the guard** and the
depth claim is reported with that caveat. G4/G5/S1/S2 PASS; the demoted marginal
gate |A−B| = **−0.117** (1/3 positive) — inconclusive, exactly the cancellation the
cell-level amendment anticipated. Registered decision-tree label:
**`state_primary`** (verbatim); the analysis script additionally emits
`joint_necessity_guard_failed` for the branch the tree lacks — both reported in
`P0_RESULT.md` §5.7. **Mechanism replacement:** the ladder's "depth distance" is a
**joint (run-length × carry-value) coverage** mismatch, and the cells trade against
each other at a fixed budget.

### P0.4 — k=0-inclusive CPT (binding vs fused completion)
**Hypothesis:** the k=1 advantage is fused task-completion ("after a demo block, sum"),
not binding.
**Design:** re-run the H6 curriculum with `--ks_train 0,1,2,3,4,5,6`, 3 seeds, 5k
steps. Evaluate k=0..6 on fresh rows.
**Gates:** k=0 ≥ 0.80 → the binding claim is retired (demos are format priming);
k=0 ≤ 0.20 while k=1 ≥ 0.60 → binding survives. **Cost:** 3 runs ≈ 2–3 h + eval.

**Outcome (2026-11-15, under `P04_PREREG.json`): `binding_survives`, 3/3 seeds.**
k=0 **0.034/0.046/0.096** (mean 0.059, seed CI [−0.023, +0.140]); k=1
**0.610/0.736/0.784** (mean 0.710); k=6 **0.908/0.980/0.988** (no dilution);
indist 0.904/0.960/0.974; retention 0.990/0.998/1.000; base 0.000/0.002/0.000;
wrong-answer demos ≤0.002 from correct; zeros 0.060–0.202. k=0 and k=1 had
identical exposure (1/7 of the CPT stream each; no k=0 rows in the 75% replay),
and the paired k=1 − k=0 difference was +0.576/+0.690/+0.688 (McNemar p ≈ 1e-90).
Exploratory val diagnostics (disclosed before the test read) ruled out format OOD,
exposure count, 2-operand fallback (0.3%), and base identifiability. The
"prompt-format artifact" reading of the k=0 floor is **retired**. Val k=0 read
higher (0.18–0.29) because the val split is an all-bases mix; restricted to the
test's own base-10/3-carry stratum it reproduces the test numbers. Boundary note:
k=1 = 0.610 on seed 1337 is a threshold-line pass; reported with intervals, not
as a binary pass. Full write-up: `P0_RESULT.md` §6.

### P0.5 - Demo schema and answer-perturbation battery (eval-only)
On saved H5/H6 checkpoints, fixed demos, fresh in-distribution rows:
- Answer ladder: correct, ±1, ±7, ±50, random, cross-row shuffled, all-zero.
- Schema ladder: answer width 3/4/5, missing `=`, 2-operand demo for a 3-operand
  query (arity conflict), scrambled left side, same-length pad.
- Base switch with **digit-subset** bases (e.g. base 9 demos, base 10 query) to test
  whether "base selection" is inference or token-vocabulary.
**Gates:** none (descriptive), but prereg the prediction: schema variables move
accuracy > 20 points; arithmetic perturbation ±1/±7 moves < 5 points; random answers
move 10-25 points. **Cost:** ~1-2 h. This replaces the +1-only wrong-answer control
with a response curve.

**Outcome (2026-11-16, under `P05_PREREG.json`): the demo block is a template plus
a base declaration — but its strongest geometry cell is invalid.** 17 conditions ×
600 fresh rows × 6 checkpoints (61,200 generations, ~50 min). Two amendments before
the read: a degenerate pad control fixed, and the space-based conditions replaced
after a smoke run showed the 19-symbol vocabulary has no space (`no_equals` →
deletion; pad → leading zeros; `arity2_pad` → leading-zero-padded 2-operand lines at
exactly baseline length). **Values are nearly free** (±1/±7/±50 = +0.0/+0.1/+0.2 pp;
shuffled +0.0; random −2.0 mean, worst −6.2) **but degenerate values are fatal**
(zeros −87.4, and `0000` is emitted 0/600 times — the circuit breaks without
copying). **`arity2`** costs 71–94 points at 12 chars but only 2–20 at 16 chars.
**Base is a vocabulary inference**: base-9 demos → 0.004–0.029 on queries with no
`9` vs 0.45–0.64 on queries containing a `9`. Registered predictions: P2/P4/P5/P7
**PASS**; P1/P3 **FAIL** (the schema effect is bimodal by seed; the 17-point
random-answer premise does not replicate). **Correction: the `lead_zero` result
(line 16→19 chars → 0.000 with one-character outputs) is INVALID** — the condition
renders a **132-token prompt against the 128-token block**, so the input was
truncated and the answer began at the context limit. M2 is **VOID** and P6's first
conjunct is **VOID**. See `P05_RESULT.md` §12. New: **seed 7 is 10–20× more
format-robust than 1337/2024 in both families** — two solution types from one
recipe.

### P0.5b — Geometry dissociation ladder (eval-only, done 2026-11-16)
Holds `=` at index 11 and moves **only the demo answer field**: one leading `0`
(`ans_w5`, line 17) or two (`ans_w6`, line 18), values unchanged, at demo counts
k = 1/2/3/6. 6 checkpoints × 14 cells × 600 fresh rows (seed 20261119; 50,400
generations, ~39 min). **Outcome: answer-field width is real and dose-like at
k ≤ 3** — one leading `0` costs 0.2–87.0 pp by seed, two cost 0.0–87.0; seed 7
loses ≤3.8 where 1337/2024 lose 38–87, replicating the two solution types on a
fresh seed and a new manipulation. **The k-axis is majority-local**: the `ans_w5`
conditional penalty is flat within 5.2 pp on 3/4 template-locked checkpoints, with
one +60.0 pp exception at k = 6 whose answer starts at token 120 (training max
118). **One cell is VOID**: `k6:ans_w6` is a 126-token prompt with 2 generation
slots, and all six checkpoints emit exactly 2 characters — the headroom, not a
choice; at k ≤ 3 the same condition emits 4-char outputs. P1 is unscorable;
absolute-position vs per-line-local was **not decided by this experiment**.
Predictions: P2 FAIL 1/4, P3 FAIL 2/4 (descriptive 3/4 within 5.2 pp), P4 PASS 5/6,
P5 PASS 2/2, P6 descriptive 2/4. Full write-up: `P05B_RESULT.md`. P0.5c then
settled the position question **against** a positional reading and **against** this
section's boundary explanation for the h5·1337 exception.

### P0.5c — Headroom-controlled geometry re-run (eval-only, done 2026-11-16)
Every cell ≥16 tokens inside the 128-token block: `base` k=5 (97), `ans_w5` k=5
(102), `ans_w6` k=4 (88) and k=5 (107), `lead_zero` k=5 (112). **Outcome**
(`P05C_RESULT.md`, seed 20261120, no amendments, M1–M4 PASS, 21,600 generations,
327 s): **P1 PASS 6/6** — `lead_zero` at k = 5 emits 1-character outputs 0–1/600,
so P0.5's collapse was the cap; **P2 PASS 6/6** — `ans_w6` at k = 5 emits 4-character
outputs 600/600, so P0.5b's k = 6 collapse was also the cap, and width damage is
flat k = 4 → 5 (largest move 6.5 pp, recovering); **P3 PASS 3/4** — +2 is worse than
+1 where there is room (the one failure is a floor interaction); **P4 FAIL** —
h5·1337's `ans_w5` conditional penalty is **0.9610 at k = 5** vs 0.9572 at k = 6 and
0.3569 at k = 1, with the answer starting at token 102 and 26 slots free, so **the
training-context-boundary explanation is withdrawn** (it is a checkpoint-specific
k-threshold between k = 3 and k = 5); **P5 FAIL 2/4** — seed 7 immune (+0.2/−4.3),
2024 intermediate (−8.2/−19.5). The binding is **per line, with no positional
component measured**.

### P0.6 — Broader retention battery (eval-only, registered 2026-11-16, **DONE**)
All nine CPT checkpoints **plus the three pre-CPT base checkpoints** on the old
2-operand task: k = 0/1/2/3/5/8, carry-depth strata 0/1/2/3, base sweep,
wrong/capped controls. Base score reported beside post-CPT score, paired per
same-seed arm. **Registered as `P06_PREREG.json`** (6 predictions, 5 controls;
2 amendments, both before any row existed):
- *amendment 1* — the base sweep uses each base's natural pair mix instead of
  3-carry queries, because base 3's entire 3-carry space (108 pairs) is burned;
- *amendment 2* — base 3 is dropped and base 6 added, because **base 3's whole
  width-3 query space (729 pairs) was consumed by the original 200k-row
  multi-base training set** (base 2: 0 of 64 fresh, base 3: 0 of 729, base 4:
  9 of 4,096, base 6: 26,758 of 46,656, base 7: 94,123 of 117,649).
16 cells × 300 fresh rows (seed 20261121, zero overlap against 791,081 known
2-operand triples) × 12 checkpoints = 57,600 generations, $0.
**Outcome:** all 6 predictions PASS (P1 9/9, P2 9/9, P3 3/3, P4 12/12, P5 12/12,
P6 12/12). k=0 floor still **exactly 0.0000** on all 9 arms; base sweep and
carry strata unchanged; wrong demos still cost nothing (|Δ| ≤ 1.3 pp on 12/12).
**But** the family-mean criteria hide four significant losses — `h4_cpt_s7`
−19.0 pp at k=1 (p = 3.2e-12), −8.0 at k=2, −3.0 at k=3, and `h6_cpt_s7` −6.3
at k=1 — while the 1337/2024 arms gain +8…+32 pp at k=1. Corrected reading:
**no broad forgetting; one significant localized low-k loss on the seed-7 arms.**
Write-up: `P06_RESULT.md`.

### P0.7 — Blocked seed design at d1 (registered 2026-11-16, **DONE**)
**Hypothesis:** the 0.50–0.80 spread is CPT-run variance, not base-checkpoint quality.
**Design:** one fresh CPT seed per base (9001/9002/9003) on the H5 curriculum
(`data/h4b_xfer` + 75% replay, 5,000 steps, identical recipe — only `--seed`
differs); base = block, run within base; fresh common rows (seed 20261122,
all-3-columns-carry base 10, k = 0..6). Report the within-base SD (pooled from
the three block pairs) and the between-base SD (of the three block means).
**Gates:** none (estimation), decision: within-base SD < 0.05 → base quality;
> 0.10 → CPT stochasticity; in between → mixed, reported as mixed.
**Cost:** 3 runs ≈ 1–1.5 h GPU, $0. Registered as `P07_PREREG.json`.
**Outcome:** C1 3/3 valid, C2 3/3 comparable, C3 zero overlap. **Within-base
SD 0.056 vs between-base SD 0.128 (ratio 0.44) → registered verdict
`mixed_undetermined`.** The plan's hypothesis (within > 0.10) is **NOT
supported**: blocks 1337/2024 reproduce to +3.4/−1.6 pp (p = 0.060 / 0.332) while
block 7 moves **+13.2 pp** (p = 2.3e-11), ahead at every k from 1 to 6. Excluding
block 7 the pooled within SD is 0.0188 (below the 0.05 threshold). Signs +/−/+
rule out a systematic run-order effect. Corrected reading: **the spread is mostly
the starting checkpoint, plus one unstable base checkpoint** — the same seed-7
base P0.6 flagged. Write-up: `P07_RESULT.md`.

**Phase 0 exit:** a corrected ladder (P0.2 ✅ **done — `floor_survives`, ordering
confirmatory on common rows**), a mechanism verdict (P0.3 ✅ **done —
joint-coverage rule, capacity trade-off found**), a binding verdict (P0.4 ✅ **done —
binding survives, format-artifact explanation retired**), a demo-layout curve
(P0.5 ✅ **done, one cell invalid — values nearly free, answer-field width real**;
P0.5b ✅ **done — width is per-line, k-axis majority-local, one cell void**;
P0.5c ✅ **done — both caps confirmed, binding is per line, boundary explanation
falsified**), a real retention battery (P0.6 ✅ **done — all 6 predictions PASS,
no broad forgetting, one significant low-k loss on the seed-7 arms**), and a
variance decomposition (P0.7 ✅ **done — `mixed_undetermined`; within-base SD
0.056 vs between-base 0.128; the plan's "CPT stochasticity" hypothesis is NOT
supported**).
Every claim in `SYNTHESIS.md` is either supported, restated, or retired. **P0.1,
P0.6 and P0.7 are done; Phase 0 is complete.**

---

## 2. Phase 1 — Generality: the subtraction ladder (**DONE 2026-11-17**, registered 2026-11-16, verdict **INCONCLUSIVE**)

**Why:** the only confirmatory test of a *law* is out-of-family replication. Borrowing
is the right family: same digit-column structure, opposite direction, one new token.

**Design (as registered in `P1_PREREG.json`, amended A1–A3 before any row existed):**
3-operand subtraction `x−y−z` in bases 3–16, width 3, with borrows of 0/1/2 out of
each column (a column can need borrow 2, mirroring the carry-2 discovery). **Four**
CPT curricula × **three NEW base checkpoints** (seeds 911/5150/2718) = **12 arms**:
`sub1` (≤1 borrowing column), `sub2` (≤2), `sub3` (natural, ≤3) and **`sub3v1`**
(the borrow COUNT is unrestricted but every borrow VALUE is exactly 1 — the
joint-coverage test). All arms: 5,000 steps, 75% replay of `data/observe1_xfer`,
budget-matched, CPT seed = base seed.

**Answer format (measured before registration):** a 4-character field would force
`|r| < B³` and delete **16.65%** of rows (the final borrow is 2 in one row in six),
so the field is **5 characters, `[sign][d3][d2][d1][d0]`** with sign ∈ {`0`,`-`}.
The demo line is 18 chars, the query 12, the k=6 prompt 120 with 8 slots free.

**Gates (the SHAPE, not the constants):** d2 (`sub1`) ≤ 0.20, d0 (`sub3`) ≥ 0.90,
d2 < d1 < d0 on ≥2/3 seeds, plus all standard controls (k=0 floor, wrong/capped/
zeros demos, indist, retention) and the P0.3 **joint-coverage** prediction
(`sub3v1` must collapse on the borrow-2 stratum). If the constants differ from
addition's, that is a result, not a failure.

**Read:** one common row set (`data/sub_common`, seed 20261123, base 10, every row's
query and demos have all three columns borrowing, k = 0…6, 2,000/k, first 500
scored), plus a **demo-controlled** row set (`data/sub_common_d1`, seed 20261128)
in which every DEMO borrow value is exactly 1 — because in the primary set only
**~2%** of rows have all-1 demo borrow profiles, so the primary borrow-1 stratum
would otherwise be contaminated by out-of-distribution borrow-2 demos and could
manufacture a false negative for the joint-coverage test.

**Implementation:** fork `gen_h4.py` → `data/gen_sub.py`; vocab 19→20 by
**appending** `-` at id 19 (never re-sort — it would remap every token);
`scripts/resize_vocab.py` appends the embedding row (the tied head follows) and
runs the post-resize gate (addition k=8 ≥ 0.95, `-` emission ≤ 0.5%); eval
extension for signed answers in `eval/sub_eval.py`. Artifacts:
`P1_PREREG.json`, `data/gen_sub.py`, `scripts/resize_vocab.py`,
`scripts/run_p1_bases.py`, `scripts/run_p1.py`, `eval/sub_eval.py`,
`scripts/p1_analyze.py`, `P1_RESULT.md`.

**Cost:** ~7–8 GPU-hours, $0, local only (no Kaggle session needed).
**Risk:** zero-heavy borrow cascades (`300−1`) need a stratified report — the
borrow-value strata (`strat_b1` / `strat_b2`) are exactly that report, and they
are registered in advance.
**Decision:** shape replicates → the regularity generalizes across an operation family;
shape fails → it was an addition-specific curriculum effect, and the claim shrinks.

**Result (2026-11-17, full write-up `P1_RESULT.md`): INCONCLUSIVE — not evaluated
at the registered scope.** Two of three bases failed the registered post-resize bar
(addition k=8: s5150 **0.9000**, s2718 **0.8780**, s911 0.9740), so only one base
is valid where the prereg needs ≥2 and **P1–P7 are `n/a`**, neither confirmed nor
refuted. The bar is now known to be mis-calibrated: the six known addition bases
span **0.8700–0.9967** (mean 0.9439), so 0.95 sits inside the seed distribution and
voids ~1/3 of legitimate bases. The corrected gate measures the **resize effect**
(`post ≥ pre − 0.01`, `-` emission ≤ 0.5%) and reports base quality as a covariate.

The **exploratory all-12-arm readout (A6, out of criterion)** is reported
separately and may never be quoted as a registered verdict:

| prediction | exploratory | note |
|---|---|---|
| P1 shape | **FAIL 0/3** | s911 ordering holds (0.000 → 0.006 → **0.804**, CI [0.769, 0.839]) but d0 misses 0.90 by 9.6 pp; s5150 0.000 → 0.008 → 0.008; s2718 0.000 → 0.000 → 0.026 |
| P2 / P3 / P4 / P6 | PASS | bases 0.000 pre-CPT; k=0 ≤0.008 on 12/12; controls within bar 12/12; retention 0.880–1.000 |
| P5 joint coverage | **FAIL** (1st 2/3, 2nd 1/3) | on s911 `sub3v1` = 0.924 (b1) / 0.000 (b2), natural 0.679 (b2), 161:0 discordant, p = 6.8e-49; d1 replicates 0.9375 / 0.000 |
| P7 d0 on `indist` | **FAIL 0/3** | but `indist` is in distribution for `sub1` (0.958), not `sub3` (0.204 vs 0.620 on natural mix) → measures demo-profile generalisation, not installation |

The shape failure is **confounded with base quality**: two bases never learned the
operation, so the only informative base is s911, where the ordering replicates and
the ceiling does not. The sharpest measured family difference is the **d1 rung**:
a dose-matched ≤2-borrow curriculum (0.034/0.220/0.746 borrow-count mix, matching
`h4`→`h6` within 0.002) transfers **+0.006** to the all-three-borrow composition,
where addition's two-carry curriculum transfers **+0.620**. Cost ≈4.8 h local, $0,
111,120 generations.

**Carry into Phase 2:** (1) gate on the resize effect, not base quality; (2) screen
bases *before* spending CPT hours; (3) state any base-quality bar as a distribution
statement, never a round number inside the spread; (4) give every "did the
operation install?" cell an in-distribution control at the arm's own demo profile.

---

## 3. Phase 2 — Scale: 12M first, 44M only if earned

**Done 2026-11-18, full write-up `P2_RESULT.md`.** Registered verdict:
**P1_capacity_d1 FAIL, P3_ordering FAIL, P2_d0_ceiling / P4_controls /
P5_retention PASS.** At 12.4M (7L/384d/6h, 15,000 steps, 3 seeds, gate 3/3)
the never-shown composition did not transfer at all: d1(k=6) = **0.000 / 0.002 /
0.000** (CI upper bound 0.0076 on the zero seeds) while the arms learn their own
distribution to 0.88–0.97, and the shown composition hits the ceiling (d0 =
0.948 / 0.966 / 0.984, family mean 0.966 ± 0.018 — the 3.2M value 0.967
replicates). The ladder **collapsed to two rungs**: composition is acquired
when the curriculum shows it and not acquired when it does not; 3.85× the
parameters and 1.88× the tokens bought the ceiling and nothing else. Per
amendment A1 this is the conservative direction (the arm also had *fewer*
tokens/parameter, 19.82 vs 40.66), and **the 44M Phase-2 arm is not earned** —
any future capacity claim needs the token-matched 12M control (~30,771 steps)
first. Descriptive (not registered, recipes differ): the 3.2M middle rung
(0.620) did not survive the recipe change, so it was never a robust property of
the curriculum. P4 PASS at 12.4M inverts the 3.2M mechanism picture: the d0 arm
is demo-answer-blind (wrong-answer demos score 0.948–0.986) but operand-bound
(zero demos collapse to 0.064–0.140). Execution was all-Kaggle after amendment
A4 (the laptop's h6 arm was OOM-killed by game memory pressure and the user
instructed no local GPU work): seed 31415 retrained on a T4, gate PASS 3/3
(k8 1.000 / 0.922 / 1.000), the read hash-pinned end to end (checkpoints and
read set as datasets with sha256 manifests), 3 aborted read-kernel attempts
each aborting **before any row was scored**, one-shot read 9 × 11 cells × 500
rows. Cost ≈ 3.2 h of the 30 h weekly quota.

**Why 12M and not 44M first:** the 44M *English* base has never seen demo-formatted
multi-base arithmetic, so running the ladder on it would confound capacity with prior
mismatch. The clean scale test needs a **12M (or 44M) base trained on the OBSERVE-1
synthetic distribution**, then the d1/d0 arms — the same prior, more capacity.

**Original design (as registered):** 3 × 12M base trainings (7L/384d/6h = 12.4M params), each must first
replicate OBSERVE-1's selection signature (k=8 ≥ 0.95, base-12 control) before any CPT;
then 6 arms (d1, d0 × 3 seeds) on fresh rows.
**Gates:** d1 ≥ 0.80 on ≥2/3 → capacity raises the rung; d0 ≥ 0.90; controls intact.
**Cost:** ~9 h bases + ~12 h arms (local) ≈ one week background. 44M synthetic ladder
only if 12M shows a positive trend; it then moves to Kaggle (~40–60 T4-h).

---

## 4. Phase 3 — Modality: the natural-language bridge (Kaggle, 25–40 T4-h)

**Why last:** it needs the 12–18 h infra work (B1–B8) and it is the highest-confound
experiment. **Task:** word-order reversal with a length axis, on the 44M English base,
because its main confound (reversal partly in the prior) is measurable with the
pre-CPT arm that already exists in the design. Codebook substitution is the cheaper
fallback but only tests loop mechanics, not the depth regularity.
**Design:** 2 seeds first; proceed to seed 3 only if both pass. CPT with 75% FineWeb
replay; frozen deployment with k demos; pre-CPT k=0/k=6 controls; English val-loss
retention gate Δ ≤ +0.05 nats registered as a separate kill condition.
**Cost:** ~25–40 T4-h + 12–18 h code.

---

## 5. Infrastructure prerequisites (from the survey)

| # | Item | Blocks | Hours |
|---|---|---|---|
| B1 | BPE encode path in CPT (44M ckpt has no `chars` key) | 44M CPT | ✅ **DONE 2026-11-17**: `train/cpt_bpe.py` — prefix-aligned BPE encoding (the answer span is found by comparing the prompt-only and prompt+answer encodings, so no prompt token is ever supervised and BPE boundary merges are handled); the phase's checkpoints carry the tokenizer file + sha256 and NO `chars` key (`train/ckpt_utils.py` accepts `chars=None`). Selftest `scripts/_selftest_cpt_bpe.py` |
| B2 | Stale-config save bug (`config: ck["config"]`) — **DONE 2026-11-17**: `train/ckpt_utils.py` saves the **live** model config (`asdict(model.cfg)`) and refuses to write a checkpoint whose tensors disagree with it; `cpt_h4.py` uses it. Selftest `scripts/_selftest_ckpt_save.py` (stale 19 vs live 20 is rejected; live 20 is saved; depth mismatch rejected) | correctness | ✅ 0 |
| B3 | 44M replay route (`train.bin` windows vs BPE-encoded jsonl) | 44M CPT | ✅ **DONE 2026-11-17**: `train/cpt_bpe.py` replays through `train/pretrain.py`'s `PackedCorpus` (raw uint16 memmap of the 2e9-token FineWeb stream), sampled as random contiguous 1024-token windows — the same route the pretraining used. The mixing rule is **token-budget** based (75% of the supervised tokens), because a 1024-token replay window against a ~20-token task row would make a row-wise 75% rule hand ~99% of the tokens to English. Registered in `P3_PREREG.json`. |
| B4 | Attention padding mask (pad id 0 attended) | BPE variable length | ✅ **DONE 2026-11-17**: `model/gpt.py` takes an optional `pad_mask` (B, T, True = real token); a real query never attends to a padded key, and a fully padded row keeps its own diagonal as a sink so the softmax never sees an all-masked row. When `pad_mask is None` the attention call is the ORIGINAL unmasked causal call, so every pre-B4 checkpoint and every recorded read is untouched — `scripts/_selftest_batchgen.py` still reproduces the recorded one-shot P1 read bit-for-bit after the change. Selftest `scripts/_selftest_pad_mask.py` |
| B5 | Vocab-resize utility (append `-` at id 19, tied head) — **DONE 2026-11-16**: `scripts/resize_vocab.py` | ~~subtraction~~ | ✅ 0 |
| B6 | `z_loss_weight` decision for CPT | 44M CPT | ✅ **DECIDED 2026-11-17**: KEEP the base's `z_loss_weight = 1e-4`. The 44M base was trained with it; changing it during CPT would change the loss surface of a model whose weights were shaped under it. `cpt_bpe.py` defaults to the checkpoint's own value (`--z_loss -1` = keep). |
| B7 | Batched eval + 44M eval path (batch-1 today; 50–100× available) — **DONE 2026-11-17**: `eval/batchgen.py`, wired into `eval/sub_eval.py` and `eval/p06_eval.py` via `--batch_size` (default 32). Prompts are bucketed by **exact token length**, so no padding mask is needed and outputs are batch-invariant. Selftest `scripts/_selftest_batchgen.py`: batched == batch-1 == the recorded one-shot read on 96 real rows. Re-running P0.6's 16-cell battery on `h4_cpt_s1337` reproduces **all 16 cells bit-for-bit** in **8.6 s** vs the recorded ~480 s (~56×). Loss evals (`measure_gap.py`) were already batched | all evals | ✅ 0 |
| B8 | Kaggle CPT notebook + dataset push | remote runs | ⏳ pending (P3_PREREG.json written 2026-11-17; the notebook attaches the existing `karthikeyanv2k/lm44m-pretrain-data` dataset and the `lm44m-s2` kernel output instead of pushing 4 GB) |
| B9 | Base-screening utility: train N bases, score **pre and post** resize on the **same** rows, gate on the resize **effect** (`post ≥ pre − 0.01`, `-` emission ≤ 0.5%), report base quality as a covariate, stop when ≥2 bases pass — **DONE 2026-11-17**: `scripts/screen_bases.py` + `gate_pre`/`effect` in `scripts/resize_vocab.py`; retro-check on P1 gives delta **+0.0000** on all three bases | every new phase (P1's INCONCLUSIVE was caused by the old gate) | ✅ 0 |

12–18 h removes every hard blocker. **B2, B7 and B9 are done** (2026-11-17):
checkpoints now save the live config, generation evals are ~56× faster and
bit-identical, and base screening gates on the resize effect. **B1, B3, B4 and
B6 are done** (2026-11-17): the 44M BPE CPT path (`train/cpt_bpe.py`) encodes
task rows with prefix alignment, replays the raw FineWeb token stream, masks
padded positions, and keeps the base's z-loss; `scripts/_selftest_cpt_bpe.py`
and `scripts/_selftest_pad_mask.py` are green. What remains is **B8** (the
Kaggle CPT notebook + inputs). B8 does not block the 12M Phase-2 arm either.

---

## 6. What to stop claiming (and what to say instead)

| Stop saying | Say instead |
|---|---|
| "Selection, not teaching" | **Template + base declaration, with the template constraint per line.** The demo answer field's width and the digit vocabulary are load-bearing; demo values need not be correct. *(P0.4: wrong answers cost ≤0.002 with k=0 in-distribution. P0.5: ±1/±7/±50 ≤0.2 pp, random ≤6.2. P0.5b: +1 char in the demo answer field costs 0–87 pp by seed. P0.5c: width damage is flat k = 4 → 5 and both "collapses" were generation caps, so the binding is per line with no positional component measured.)* |
| "Demos matter for presence and format, never content" | **Values are free if well-formed; degenerate values are fatal.** ±1/±7/±50 ≤0.2 pp and random ≤6.2 on 6 checkpoints, but all-zero demos cost **87 points**. The 17-point random-answer premise **did not replicate** (P0.5). |
| "All schema variables are load-bearing" | **Only some, and bimodally.** Base-9 demos hurt 6/6 (−63…−71 pp); arity costs 71–94 at 12-char lines but 2–20 at 16; seed 7 tolerates nearly every format change. Registered P1 **failed**. |
| "Demo length can be controlled with padding" | **Not in a 19-symbol vocabulary, and P0.5's demonstration of it is invalid.** The attempted inert control (`sch_lead_zero`) rendered a **132-token prompt against a 128-token block**, so its 0.000 / one-character result is a context-edge artifact, not a geometry decision. P0.5c's valid k = 5 version emits four-character outputs 599–600/600 — the residual damage (0–89 pp) is real but is not a length decision. What is clean is answer-field width: P0.5b's `ans_w5`/`ans_w6` hold `=` fixed and still cost 0–87 pp by seed. |
| k=0 as a selection signature | k=0 is **out of distribution**; report it as a bound, and use the k=0-inclusive arm (P0.4). *(P0.4 ran it: k=0 in-distribution still fails at 0.059, so the floor was never a format artifact — retired.)* |
| "The depth-distance law" | **A depth-distance regularity** at one family, one scale, one architecture; carry-state coverage is not excluded. *(P0.3: replaced by the joint-coverage rule — carry-2 state coverage is necessary, and the cells trade against each other.)* |
| "H5 failures are arithmetic, not format" | 18–44% of H5 errors are **unreduced column sums emitted as base-16 digits**; the rest are a one-unit carry under-count. |
| "One demo is worth most of the binding" | k=1 is confounded with prompt shape and demo draw (0.71–0.78 across draws); pending P0.4. *(P0.4 resolved it: +0.65 at **identical** exposure, paired p ≈ 1e-90 — the demo block is a trigger, not a payload.)* |
| "Retention ≥0.99 throughout" | Retention on **one ceiling test** (base 0.958); the broad battery is P0.6. *(P0.6 ran it: all 6 predictions PASS on 12 checkpoints × 16 cells; k=0 floor still exactly 0.0000; base sweep and carry strata unchanged; wrong demos still cost nothing. **But** four significant losses survive, all on the seed-7 arms — `h4_cpt_s7` −19.0 pp at k=1 (p = 3.2e-12), −8.0 at k=2, −3.0 at k=3, `h6_cpt_s7` −6.3 at k=1 — so "throughout" is too strong: it is *no broad forgetting, plus one significant localized low-k loss on the seed-7 arms*.)* |

---

## 7. Decision tree after Phase 0 — branches that fired

- **P0.3 cell verdict (fired: coverage necessary, G2 guard failed):** the registered
  tree landed on `state_primary`, but its premise ("depth ≤2 with enriched carry-2
  can stand in for depth 3") is contradicted by the data — B is 0.316 *below* H6 on
  all-1 rows. The synthesis therefore states the **joint-coverage rule** ("cover the
  (run-length × carry-value) cells the deployment will face, at the deployment mix")
  and records the capacity trade-off (+0.154 / −0.111), rather than declaring either
  factor primary. Phase 1's subtraction prereg **did** test the **joint-coverage**
  prediction rather than a depth-only shape gate, and it replicated: on the one
  informative base `sub3v1` scored 0.924 on borrow-1 queries and exactly 0.000 on
  borrow-2, against the natural arm's 0.679 (161:0 discordant, p = 6.8e-49).
- **P0.4 (fired: `binding_survives`):** the demo block specifies the task and
  triggers a weight-installed circuit; demo arithmetic content is ignored. "Binding"
  survives as *demos are necessary for task completion in this setup*; the
  *format-artifact* reading of the k=0 floor is retired.
- **P0.2 (fired: `floor_survives`):** the d2 floor is a coverage fact, not a
  budget artifact (+0.001 at k=6 for a 67% budget increase, p = 1.0), and the
  ladder ordering is confirmatory on fresh common rows (0.005 / 0.620 / 0.967).
  H5 stays a partial rung. The budget axis is closed; no restatement of the
  ladder is needed.
- **P0.7 within-base SD > 0.10:** **fired and did not hold.** The measured
  within-base SD is **0.056** (below the 0.10 threshold), against a between-base
  SD of **0.128** → registered verdict `mixed_undetermined`. Two of three bases
  reproduce to +3.4 / −1.6 pp; the seed-7 block moves +13.2 pp (p = 2.3e-11).
  Report d1 as a distribution with a seed-level interval, never a point — and
  treat the **starting checkpoint**, not the recipe, as the larger source of
  spread. *(P0.2 sharpened the stakes: the common-row seed CI at d1 is
  [0.264, 0.976].)*
- **P0.6 (fired: all 6 predictions PASS, with one disclosed exception):**
  retention of the old 2-operand task is **broad** — the k=0 floor survives
  exactly (0.0000 on all 9 arms and all 3 bases), the base sweep and carry
  strata are unchanged, and the content-insensitive selection circuit survives
  (wrong demos ≤ 1.3 pp on 12/12). But the registered family-mean statistics are
  **not sensitive to a per-arm low-k loss**, and one exists:
  `h4_cpt_s7` −19.0 pp at k=1. Any future "no forgetting" claim must be
  per-arm, not family-mean.

**Open follow-up that P0.4 itself created:** a k=0 exposure ladder (raise the
bare-prompt share well above 14.3%) to test whether the bare-prompt mode is
learnable at all, and a depth-3 arm carrying H6's *own* carry-2 enrichment to
separate "depth matters" from "the 40% dose cost B its all-1 competence". Both need
their own pre-registrations and fresh test rows.

---

## 8. The single next action

~~P0.3 + P0.4~~ **Done (2026-11-15, `P0_RESULT.md`).** ~~P0.2~~ **Done
(2026-11-16, `P02_RESULT.md`)** — the budget axis is closed and the ladder is
confirmatory. ~~P0.5~~ **Done (2026-11-16, `P05_RESULT.md`)** — the demo trigger
decomposes into layout + base; its `lead_zero` cell is retro-invalidated (132 > 128).
~~P0.5b~~ **Done (2026-11-16, `P05B_RESULT.md`)** — answer-field width is real,
dose-like and seed-split at k ≤ 3; the k-axis is majority-local; the decisive
`k6:ans_w6` cell is **void** (126 tokens, 2 slots). ~~P0.5c~~ **Done (2026-11-16,
`P05C_RESULT.md`)** — both cap suspicions confirmed (`lead_zero` k=5 and `ans_w6`
k=5 emit full-length outputs 599–600/600 and 600/600); **P4 FAIL** falsifies the
h5·1337 context-boundary explanation (penalty already 0.9610 at k = 5, answer start
102, 26 slots free); P5 FAIL 2/4 (seed 7 immune, 2024 intermediate).

**P0.6 and P0.7 closed Phase 0.** ~~P0.6~~ **Done
(2026-11-16, `P06_RESULT.md`)** — 57,600 generations over 12 checkpoints × 16
cells; all 6 registered predictions PASS; k=0 floor still exactly 0.0000; wrong
demos still cost nothing; **but** the family-mean criteria hide four significant
losses, all on the seed-7 arms (`h4_cpt_s7` −19.0 pp at k=1, p = 3.2e-12), so the
honest reading is *no broad forgetting, one significant localized low-k loss*.
~~P0.7~~ **Done (2026-11-16, `P07_RESULT.md`)** — within-base SD **0.056** vs
between-base SD **0.128** → registered verdict `mixed_undetermined`; the plan's
"CPT stochasticity" hypothesis is **not supported**; two of three bases
reproduce to +3.4/−1.6 pp while the seed-7 block moves +13.2 pp (p = 2.3e-11).

~~Phase 1 (subtraction ladder)~~ **Done (2026-11-17, `P1_RESULT.md`)** —
registered verdict **INCONCLUSIVE**: two of three bases failed the registered
post-resize bar (0.9000 / 0.8780 vs 0.95), leaving 1 valid base where the prereg
needs ≥2, so P1–P7 are **n/a**, not refuted. The gate is mis-calibrated against
the observed six-base spread (0.8700–0.9967), and the corrected gate is recorded
in `P1_RESULT.md` §7 / `AUDIT.md` §9. The exploratory all-12-arm readout (A6,
out of criterion) gives shape **0/3**, confounded with two bases that never
learned subtraction; on the one informative base (s911) the ordering replicates
(0.000 → 0.006 → 0.804) and the d0 ceiling misses 0.90 by 9.6 pp, while the
joint-coverage prediction replicates (0.924 / 0.000, 161:0 discordant). Seeds
**911 / 5150 / 2718 are now burned** (as are 20261123/20261124–28 for rows).

**Phase 1 must not be re-run as-is.** The next action was **Phase 2 gating
infrastructure**, not another subtraction sweep: fix the base-screening step so a
phase cannot burn 3 h of CPT on void bases (`P1_RESULT.md` §7 lists the four
fixes), then run the 12M scale arm. **Done (2026-11-18, `P2_RESULT.md`):** the
screening gate ran before any arm (gate PASS 3/3), the 12M arm ran to a
registered verdict — **d1 FAIL at 0.000, the rung is coverage-bound at this
scale** — and the 44M Phase-2 arm is therefore **not earned**. The 44M path's
infra blockers (B1–B4, B6) are done; B8's notebook is built. What remains
44M-adjacent is **Phase 3** (§4), which answers a different question on the
English base and starts from its own registration.

**One design consequence from P0.6/P0.7 that Phase 1 had to honour:** the
checkpoint, not the recipe, is the unit of reproducibility. The seed-7 base
checkpoint is the one P0.6 found to regress on the old task and the one P0.7
found to be non-reproducible across CPT runs. Phase 1 therefore either
(a) blocks on base checkpoint the way P0.7 did, or (b) runs two CPT seeds per
base for at least one rung. It chose (a) — three fresh bases, one CPT seed each —
and the failure mode was different from the one anticipated: the bases were
fine, but the **post-resize screen** voided two of them on a bar that sits inside
the known base distribution. The block-on-base rule was right; the screen that
operationalised it was wrong.

**Phase 1's registration and amendments** are in `P1_PREREG.json`: A1 (borrow
depth is a COUNT of borrowing columns), A2 (fixed curriculum seeds), A3 (two
supplementary readouts: a natural-mix cell and a demo-controlled row set),
A4 (unpaired gap CIs), A5/A6 (void handling, written before the read). See §2
for the registered design and the result.
