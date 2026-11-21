# Growth-loop synthesis — what the H4 → H5 → H6 arc and the P0 decisive pair established

**Date:** 2026-11-16 (updated after P0.2, P0.3, P0.4, P0.5, P0.5b, P0.5c, **P0.6 and P0.7**)
**Scope:** the growth loop at 3.2M params (4L/256d/4h, V=19, block 128, char-level BPE),
on the OBSERVE-1 base checkpoints, on synthetic 3-operand addition in bases 3–16.
**Verdict in one line:** growth works as offline prior expansion plus deployment-time
selection — and its cost is now measured: a composition is deployable at **0.98** when
the prior contains it exactly, **0.64** when the prior is one compositional step short,
and **0.00** when it is two steps short. **P0.3 shows the "step" is a coverage
mismatch over joint (run-length × carry-value) cells, and that the two factors
compete for a fixed prior budget. P0.4 shows the demo block is a *trigger* for a
weight-installed circuit, not a teacher and not a payload. P0.5 shows what the
trigger is made of: a template plus a base declaration — arithmetic values are
nearly free, layout is not. P0.5b then **invalidated P0.5's most dramatic layout
number**: the 19-character `lead_zero` line was a 132-token prompt against a
128-token block, so its 1-character collapse was a context-edge artifact. What
survives is **answer-field width**: one leading `0` costs 0–87 points depending on
seed, a second costs 19–67 more on the checkpoints with generation headroom, and
seed 7 loses ≤3.8 at k ≤ 3. P0.5c then settled the reading with headroom in every
cell: the collapse does not reproduce (599–600/600 outputs are 4 characters), the
damage is **flat from k = 4 to k = 5**, and the one big k-exception is **not** a
context-boundary effect — it is already maximal at k = 5, 12 tokens inside the
training maximum. The binding is **per line**, and the exception is
checkpoint-specific, not positional.**

**Full detail of the decisive experiments:** `P0_RESULT.md` (P0.3 + P0.4),
`P02_RESULT.md`, `P05_RESULT.md`, `P05B_RESULT.md`, `P05C_RESULT.md`,
**`P06_RESULT.md`, `P07_RESULT.md`.** **Phase 2 (2026-11-18,
`P2_RESULT.md`):** at 12.4M params the coverage story **strengthens** — the d1
curriculum is absorbed (in-distribution 0.88–0.97) but installs **nothing** on
the never-shown composition (d1 = 0.000/0.002/0.000, McNemar d1-vs-d2 p = 1.0),
while the shown composition hits the ceiling (d0 = 0.948/0.966/0.984,
replicating the 3.2M 0.967). The ladder is **coverage-bound, not
capacity-bound**: 3.85× params + 1.88× tokens bought the ceiling and nothing
else, so the 44M Phase-2 arm is not earned. P4 at 12.4M inverts the 3.2M
mechanism reading: the d0 arm is **demo-answer-blind** (wrong-answer demos
0.948–0.986) but **operand-bound** (zero demos 0.064–0.140) — the demos are a
structural template the computation runs on, not an answer signal.**

---

## 1. The mechanism, in one paragraph

Competence lives in the weights as transformations, not as token strings. Repetition —
offline continued pre-training with replay — installs a transformation into the prior
without destroying the previous one. At deployment, with frozen weights, in-context
demos do not teach and do not create: they **bind** — they tell the model which
transformation to apply and in what format. What demos cannot do is supply a
transformation the prior lacks, and what the prior cannot do is stretch more than one
compositional step. The loop is: *repeat offline, bind online, and keep the deployment
target within one step of what you trained.*

---

## 2. The evidence chain

| Experiment | Question | Result | Doc |
|---|---|---|---|
| OBSERVE-1 | Do demos teach or select? | k=8: 0.967/0.973/1.000; **wrong-answer demos 0.963–1.000**; matched-prior repetition at k=8: **0.003**; weight updates cause real forgetting | `AUDIT.md` §5–6 |
| STRUCTURE-1 | Where does an IID-trained model break? | Chained carries 1.000/1.000/0.290/**0.000** — exactly at the composition the distribution omitted | `AUDIT.md` §4 |
| H4 | Can demos select a composition the prior lacks? | CPT ≤1 carry: operation learned (in-dist 0.958–0.998, retention 0.998–1.000); 3-carry composition **0.000–0.010 at every k**; demos ignored | `H4_RESULT.md` |
| H5 | What if the prior is one carry short? | k=6 **0.498/0.800/0.634**, dose-response on every seed, all selection controls intact; registered gate ≥0.80 on **1/3** seeds | `H5_RESULT.md` |
| H6 | What if the prior contains it exactly? | k=6 **0.946/0.990/0.994**, all gates **3/3 seeds**, format 1.000, retention 0.998 | `H6_RESULT.md` |
| **P0.3** | Is the ladder a depth effect or a carry-state coverage effect? | **carry-2 state coverage is necessary**: at fixed depth 3, removing carry-2 takes carry-2 test rows to **0.000/0.000/0.000** while leaving all-1 rows indistinguishable from H6 (+0.001). Carry-2 enrichment at depth ≤2 gains **+0.154** on carry-2 rows and **loses 0.111** on all-1 rows (0/3) — the factors compete for prior capacity | `P0_RESULT.md` §5 |
| **P0.4** | Is the k=0 floor a prompt-format artifact, or does a bare prompt simply not invoke the task? | **binding survives** (3/3): with k=0 in-distribution, bare prompts score **0.034/0.046/0.096** while one demo scores **0.610/0.736/0.784** at *identical* exposure (paired p ≈ 1e-90). Demo content costs ≤0.002; zeros collapse | `P0_RESULT.md` §6 |
| **P0.2** | Is the d2 floor a budget artifact? Is the ladder ordering real on common rows? | **`floor_survives` (3/3)**: doubling H4's budget to 5,000 steps moves k=6 by **+0.001** (p = 1.0). Common-row ladder **0.005 / 0.620 / 0.967** at d2/d1/d0, both adjacent pairs 3/3 seeds, McNemar p ≤ 4e-31; H5's ≥0.80 gate confirmed **failed** on fresh rows (max 0.778) | `P02_RESULT.md` |
| **P0.5** | What does the demo block actually carry — content or schema? | **Values are nearly free, layout is not**: ±1/±7/±50/shuffled ≤0.2 points, random ≤6.2, but zeros −87.4. Arity is nearly free at matched line length (arity2 −71…−94 at 12 chars vs −2…−20 at 16). Base-9 demos: 0.004–0.029 on queries compatible with base 9 vs 0.45–0.64 when the query contains a `9`. **Its `lead_zero` geometry headline (3 chars → 1 correct digit) is invalid: 132-token prompt vs 128 block** | `P05_RESULT.md` |
| **P0.5b** | Which geometry variable binds — absolute position or a per-line local rule? | **Answer-field width is real and dose-like at k ≤ 3**: one leading `0` on the demo answer costs 0.2–87.0 points by seed, two cost 0.0–87.0; seed 7 loses ≤3.8 where seeds 1337/2024 lose 38–87. The k-axis is **majority-local** (`ans_w5` flat within 5.2 pp on 3/4 template-locked checkpoints). The decisive k=6 `ans_w6` cell is **VOID** (126-token prompt, 2 slots) — P0.5c then confirmed the void was the cap | `P05B_RESULT.md` |
| **P0.5c** | With headroom in every cell: was `lead_zero`'s collapse the cap, was `ans_w6`'s k=6 collapse the cap, and was h5·1337's k=6 jump a context boundary? | **The first two were the cap; the third was not a boundary.** `lead_zero` k=5 → 599–600/600 four-character outputs (1-char ≤0.0017; P1 PASS 6/6). `ans_w6` k=5 → 600/600 four-character (P2 PASS 6/6), and damage is flat k=4→k=5. **h5·1337 `ans_w5` k=5 conditional penalty is +96.1** vs +95.7 at k=6 and +35.7 at k=1 — the jump is already maximal at answer-start 102, so **the boundary explanation is withdrawn** (P4 FAIL). P5 FAIL 2/4 (seed 7 immune, 2024 intermediate) | `P05C_RESULT.md` |
| **P0.6** | Did the 3-operand CPT damage the old 2-operand task — broadly, or only where it was already saturated? | **All six registered predictions PASS** (P1 9/9, P2 9/9, P3 3/3, P4 12/12, P5 12/12, P6 12/12) on 57,600 generations over 12 checkpoints × 16 cells. The **k=0 floor is still exactly 0.0000** on all 9 arms and all 3 bases; the base sweep and carry strata are unchanged (family-mean deltas +0.0…+2.0 and +0.0…+6.3); **wrong-answer demos still cost nothing** (|Δ| ≤ 1.3 pp on 12/12). But the family-mean criteria **hide a real low-k regression on the seed-7 arms**: `h4_cpt_s7` −19.0 pp at k=1 (p = 3.2e-12), −8.0 at k=2, −3.0 at k=3; `h6_cpt_s7` −6.3 at k=1. The 1337/2024 arms *gain* +8…+32 pp at k=1 | `P06_RESULT.md` |
| **P0.7** | Is the d1-rung spread (0.498/0.800/0.634) CPT-run variance or base-checkpoint quality? | **Blocked design: within-base SD 0.056 vs between-base SD 0.128 (ratio 0.44) → registered verdict `mixed_undetermined`.** The plan's hypothesis (CPT stochasticity dominates, within > 0.10) is **not supported**. The structure is not uniform: blocks 1337 and 2024 reproduce to **+3.4 and −1.6 pp** (neither significant), while block 7 moves **+13.2 pp** (p = 2.3e-11) — and block 7 is ahead at *every* k from 1 to 6. Excluding block 7, the pooled within SD is 0.0188. Signs are +/−/+, so there is **no systematic run-order effect** | `P07_RESULT.md` |

Every CPT run used batch 128, lr 5e-4 cosine, and **75% replay** of the original
OBSERVE-1 distribution. **H4 used 3,000 steps; H5 and H6 used 5,000** — P0.2 then
re-trained the H4 arm at 5,000 steps on the unchanged data and showed the budget
moves nothing (+0.001 at k=6, p = 1.0), so the ladder is now budget-matched at its
bottom rung. Every test read was one-shot, after a pre-registered budget freeze,
on fresh test rows (seeds 1337 / 7331 / 4242, plus P0.2's common set 20261117).

---

## 3. The claims, as they now stand

**C1 — Weights carry transformations; the demo block supplies a per-line template
and a base, then triggers them.**
P0.4 tightened this from "selection" to **retrieval of a fixed circuit**. P0.5 (17
conditions × 600 fresh rows × 6 checkpoints) decomposed what the demo block actually
carries, and the answer is not "content" or "schema" but **layout plus digit
vocabulary**:

- **Values are nearly free if well-formed.** ±1, ±7 and ±50 shift all demos'
  answers: **≤0.2 points** each. Cross-row shuffled answers: **+0.0**. Random
  answers: **≤6.2 worst cell**. Only *degenerate* content breaks the circuit —
  all-zero demos cost **87 points** — and even then the model never copies
  (`0000` emitted 0/600 times); it keeps trying to add and fails.
- **Answer-field width is the carrier — within a line.** Rendering the demo answer
  one character wider with a leading `0` (values unchanged, demo line 16→17) costs
  **0–87 points depending on seed**; two leading zeros (line 18) cost **19–67 more**
  on the three template-locked checkpoints with generation headroom, while seed 7
  loses **≤3.8** (P0.5b, fresh rows). The original `lead_zero` claim — three extra
  characters collapsing all six checkpoints to one correct digit — is
  **withdrawn**: that condition rendered a **132-token prompt against a 128-token
  block** (`P05_RESULT.md` §12), and P0.5c re-ran it with 16 tokens of headroom:
  **599–600/600 outputs are four characters** (`P05C_RESULT.md` §6.1). The
  constraint is **per line**, not an absolute offset: at k = 4 → 5 the width damage
  is flat (largest move 6.5 points, in the recovering direction), and the one big
  k-exception (h5·1337, +96 at k = 5) is **not** a training-context boundary effect
  — the answer starts at token 102 there, 12 tokens inside the training maximum.
- **Arity is nearly free once length matches.** 2-operand demos cost 71–94 points
  at 12 chars and only 2–20 points when padded by leading zeros to exactly 16
  chars. The model matches a per-line template, not an operand count.
- **Base is a token-vocabulary inference.** Base-9 demos drive accuracy to
  **0.004–0.029** on queries with no `9` (compatible with base 9) and only to
  **0.45–0.64** on queries containing a `9` (impossible in base 9). The query's
  digits can veto the base the demos imply.

So the honest sentence is no longer "demo content is ignored". It is: **a demo
block must be a well-formed arithmetic example in the right layout and base; its
values need not be correct.** The 2026-11-15 review retired "content never matters";
P0.4 retired "selection"; P0.5 retires "schema" as a single variable; P0.5b
retires "geometry" as a single variable too — width binds per line; P0.5c then
shows the binding has no positional component (damage flat k = 4 → 5, and the one
k-exception is a checkpoint threshold, not a context boundary). One more
thing P0.5 found, which no prior rung could see: **the same recipe yields two
solution types** — a geometry-locked template matcher (seeds 1337, 2024) and a
10–20× more format-robust calculator (seed 7, in both families; still damaged by
a short answer field). The template reading describes the majority solution, not
the only one.

**C2 — The growth loop is versioned offline CPT + frozen deployment.**
CPT added the 3-operand operation at three depths with retention **0.992–1.000**
throughout. No online weight updates anywhere in the loop. Matched-prior repetition
(0.003) shows demos cannot substitute for the offline step. P0.4 confirms the loop
runs at a fixed budget: adding k=0 rows cost 1–4 points at every k ≥ 1 and left
the demo-conditioned ceiling intact (k=6 0.959 vs H6's 0.975).

**C3 — Coverage is over joint (run-length × carry-value) cells, and the factors compete.**
P0.3 replaced the depth-distance story with a two-factor coverage rule. Arm A
(depth 3, carry-2 absent) is **indistinguishable from H6 on all-1 rows** (+0.001,
CI −0.009/+0.012) and **exactly zero on carry-2 rows** (0.000/0.000/0.000; 652 of
652 carry-2 rows lost across three seeds, zero discordant pairs in A's favour).
Arm B (depth ≤2, carry-2 at 40% — 2.5× H5's density) gains **+0.154** on carry-2
rows (3/3) but **loses 0.111** on all-1 rows (0/3). Enriching one cell in the prior
reallocates capacity away from another at a fixed budget, which is why the
marginal |A−B| gate was a null (−0.117, 1/3 positive) while both cells moved
strongly in opposite directions. **The rule is now: cover the cells the deployment
will actually face, at the deployment's own mix.** The depth-distance ladder
itself is now **budget-matched and confirmatory**: P0.2 re-trained H4 at 5,000
steps on the unchanged data (k=6 moves +0.001, p = 1.0) and re-scored the whole
ladder on one fresh common test set — **0.005 / 0.620 / 0.967** at
d2 / d1 / d0, both adjacent pairs 3/3 seeds at McNemar p ≤ 4e-31, reproducing the
burned exploratory re-score (0.003 / 0.619 / 0.964) within 0.013 per rung. It
remains a *description* of one deployment axis in one family, not a law.

**C4 — Demo count is dominated by prior coverage (provisional, caveat resolved).**
At exact depth, **one demo** recovers 0.66–0.79. At distance 1, six demos recover
0.50–0.80. The prior's coverage sets the ceiling; the demo count only determines
how much of it is reached, and it saturates by k≈4. **The caveat is now
resolved:** P0.4 trained k=0 explicitly and the floor did *not* move (0.000–0.004 →
0.034–0.096), so the k=0 floor was never a prompt-format artifact. The curve
sharpens into a **step at k=1** (0.059 → 0.710, mean) followed by a slow rise to
0.959 at k=6 — a trigger, not a gradient.

**Phase 1 (subtraction, `P1_RESULT.md`) — out-of-family replication: registered verdict INCONCLUSIVE.**
Four subtraction curricula (`≤1`, `≤2`, natural `≤3` borrowing columns, plus a
borrow-value-restricted arm) × **three new** base checkpoints, 5-char signed
answers, 12 arms, one fresh read plus a demo-controlled replication set. The
phase **did not produce a registered answer**: two of three bases fell below the
pre-registered post-resize bar (s5150 **0.9000**, s2718 **0.8780** against
addition k=8 ≥ 0.95), so the registered scope has one base where the prereg
requires two, and P1–P7 are **n/a — not evaluated**, not refuted. That bar is
now known to be mis-calibrated: the six known addition bases span
**0.8700–0.9967** (mean 0.9439), so 0.95 sits *inside* the base distribution and
voids about a third of legitimate draws. The corrected gate measures the resize
*effect* (`post ≥ pre − 0.01`) and treats base quality as a covariate.
Re-scoring the three P1 bases pre- and post-resize gives **delta +0.0000 on all
three** (`runs/base_screen.json`), so the corrected gate would have kept every
base and the phase would have been evaluable.

The exploratory all-12-arm readout (A6, **out of criterion**) is the only
reading available, and it says:

- **Controls and outside-prior replicate.** Bases are at 0.000 pre-CPT;
  k=0 floor ≤0.008 on 12/12 arms; wrong/capped demos move k=6 by ≤0.10 and zeros
  cost ≤0.30 on 12/12; retention 0.880–1.000.
- **The ladder shape fails 0/3, but only one base learned the task.**
  s911 **0.000 → 0.006 → 0.804** (ordering holds; d0 misses 0.90 by 9.6 pp,
  CI [0.769, 0.839]); s5150 0.000 → 0.008 → **0.008**; s2718 0.000 → 0.000 →
  **0.026**. The failure is confounded with base quality and is **not** evidence
  that subtraction lacks a ladder.
- **The d1 rung is the sharpest family difference.** A dose-matched ≤2-borrow
  curriculum (borrow-count mix 0.034/0.220/0.746, matching `h4`→`h6`) transfers
  **+0.006** to the all-three-borrow composition; addition's two-carry curriculum
  transfers **+0.620**. Same dose, opposite result.
- **Joint coverage translates.** `sub3v1` (borrow count free, borrow value fixed
  at 1) scores **0.924** on borrow-1 queries and **exactly 0.000** on borrow-2,
  against the natural arm's 0.679 there: **161 discordant rows to 0**
  (p = 6.8e-49), and the demo-controlled set replicates it (0.9375 / 0.000).
  P0.3's coverage rule holds in a second family, on one base.
- **P7's `indist` cell measured the wrong thing.** It is in distribution for
  `sub1` (0.958) and out of distribution for `sub3` (whose training rows have
  three borrowing columns 54% of the time), which scores 0.204 there but 0.620
  on the natural mix. It measures **demo-profile generalisation**, not operation
  installation (`AUDIT.md` §9).

---

## 4. The engineering recipe this implies

1. **Expand offline, with replay.** Versioned CPT at 75% replay installs a new
   transformation at ≥0.90 in-distribution while the old skill stays ≥0.99.
2. **Cover the joint cells the deployment will face.** Not one marginal. P0.3:
   missing the carry-2 state at depth 3 costs *everything* on carry-2 rows (0.000);
   having carry-2 at 2.5× density but no depth 3 still fails the depth-3 rows;
   enriching one cell at the expense of another is zero-sum (−0.111 on all-1 rows,
   0/3 seeds positive). Sample the prior at the deployment mix, and treat any
   deviation as a capacity reallocation, not a free win.
3. **Keep the deployment composition within one step of the prior.** One compositional
   step of slack costs roughly a third of performance and introduces seed variance;
   two steps cost everything.
4. **Bind with demos, cheaply — and for the right reason.** One demo at matched format
   is worth most of the binding (+0.65 at equal exposure, P0.4) and more demos buy
   graceful degradation, not skill. But the demo is a **trigger**, not information:
   do not expect its arithmetic content to help (wrong answers cost ≤0.002).
5. **Do not expect in-context teaching.** If the composition is not in the weights, no
   prompt will install it — P0.4 shows a bare prompt does not invoke a composition
   that *is* in the weights either. That is the whole difference between CPT and
   prompting.

---

## 5. What is *not* established

- **Scale.** Everything above is 3.2M params. The 44M S3 baseline (val 3.5157, BPB
  1.0683, no memorization) exists but the ladder was never run on it. Whether the
  distance-1 rung rises with capacity is open.
- **Generality.** One composition family (carry chains in addition), one deployment
  axis (run length × carry value). **Borrowing was attempted (Phase 1) and did not
  produce a registered answer**: the verdict is INCONCLUSIVE because a mis-calibrated
  base screen voided two of three bases, and the exploratory readout is confounded
  with two bases that never learned the operation. On the one informative base the
  ordering replicated and the ceiling did not. Length extrapolation and nesting are
  untested. The law is a measurement, not yet a law of nature.
- **Depth, cleanly.** P0.3's depth comparison passed its threshold (H6 − B = +0.316
  on all-1 rows, 3/3, p ≈ 0) but **failed its competence guard** (B reached 0.675,
  not ≥0.80). So: no depth-≤2 arm recovered depth 3 — but "depth 3 is an independent
  primitive" is not yet separable from "the 40% carry-2 dose degraded B's all-1
  competence", which G3's collateral shows is a real effect.
- **The density optimum.** Arm B used one dose (40%). Since enrichment costs the
  other cell, where the optimum sits is unknown.
- **Seed variance at distance 1 — source now mapped (P0.7).** H5's partial rung is
  **confirmatorily partial**: on P0.2's fresh common rows no seed reaches the 0.80
  gate (max 0.778), mean 0.620 with a wide seed-level CI [0.264, 0.976]. P0.7's
  blocked design (a second CPT run from the same base checkpoint) puts the
  **within-base SD at 0.056** against a **between-base SD of 0.128** — ratio 0.44,
  registered verdict `mixed_undetermined`. The plan's hypothesis ("the spread is
  CPT-run variance") is **not supported**: two of three bases reproduce to
  **+3.4 and −1.6 pp**, and the whole within-base variance comes from the
  **seed-7 block, which moves +13.2 pp between two runs of the same recipe from
  the same base** (p = 2.3e-11), ahead at every k from 1 to 6. Excluding that one
  block, the pooled within SD is 0.0188. So the spread is **mostly the starting
  checkpoint, plus one unstable base checkpoint** — and the plan's prediction
  that it is CPT stochasticity is **withdrawn as supported**.
- **Retention is broad, but not uniform (P0.6).** The old 2-operand task is
  retained by all nine CPT arms on all six registered readouts, and the k=0 floor
  is still exactly zero. But the arms are **not** interchangeable: the 1337/2024
  arms *gain* on the old task at low k (+8…+32 pp), while `h4_cpt_s7` loses
  **19.0 pp at k=1** (p = 3.2e-12) and `h6_cpt_s7` loses 6.3 pp (p = 0.032). The
  prior single-cell "retention 0.998–1.000" was true but saturated; the broad
  battery shows the same checkpoints differ **below the ceiling**. What causes
  the seed-7 loss is **not settled** — the seed-7 base is also the one P0.7
  found to be non-reproducible, which is a hypothesis, not a finding.
- **Why the bare prompt fails.** P0.4 rules out format OOD, exposure count, 2-operand
  fallback, and base identifiability. It does **not** explain the mechanism — only
  that bare-prompt errors are 4-digit arithmetic errors (40% under-count, 36.5%
  over-count). A k=0 exposure ladder is the obvious follow-up.
- **Absolute position vs a per-line local rule — resolved toward local.** P0.5c re-ran
  the same manipulations with 16–48 tokens of headroom per cell. The answer-field
  width damage is **flat from k = 4 to k = 5** (−65.7→−66.0, −77.3→−73.0,
  −90.2→−89.5, −60.3→−54.8; largest move 5.5 points, recovering), and both cap
  cells emit full-length outputs once uncapped: `lead_zero` k=5 → 599–600/600
  four-character, `ans_w6` k=5 → 600/600 four-character. The one non-flat k-axis (h5·1337, +96 at k = 5 vs +36 at k = 1)
  is **not** a training-context boundary effect — the answer starts at token 102,
  12 tokens inside the training maximum, and the penalty is already maximal. So the
  binding is per line; what remains unexplained is a checkpoint-specific k-threshold
  between k = 3 and k = 5 (k = 4 `ans_w5` not run), not a position rule.
- **Why seed 7 is format-robust.** Not a ceiling effect (s2024 has the highest
  baseline and loses the most), not a family effect (it holds in both), not a
  base effect (s7 pays the same base-9 cost). Whether it is optimisation luck or a
  different circuit needs an attention probe.
- **English.** The loop was tested only on the synthetic OBSERVE-1 bases. Nothing here
  demonstrates growth on natural language — that bridge (44M base → CPT → in-context
  deployment) was never built.
- **Online learning.** Explicitly out of scope and argued against: demos with weight
  updates cause catastrophic forgetting (OBSERVE-1), and without updates they teach
  nothing (0.003). The loop is offline-only, by design and by evidence.

---

## 6. Cost

$0. All CPT runs and evaluations ran on a local RTX 3050 (6GB) or Kaggle free tier;
each 5,000-step CPT arm is roughly 80M training tokens, a few GPU-hours. The 44M
baseline (1.47B tokens over 45,000 steps) was the only large run, on Kaggle T4s.

---

## 7. Where everything lives

| Artifact | Path |
|---|---|
| Pre-registrations | `H4_PREREG.json`, `H5_PREREG.json`, `H6_PREREG.json`, `P03_PREREG.json`, `P04_PREREG.json`, `P02_PREREG.json`, `P05_PREREG.json`, `P05B_PREREG.json`, `P05C_PREREG.json`, `P06_PREREG.json`, `P07_PREREG.json`, **`P1_PREREG.json`** |
| Result documents | `H4_RESULT.md`, `H5_RESULT.md`, `H6_RESULT.md`, `P0_RESULT.md`, `P02_RESULT.md`, `P05_RESULT.md`, `P05B_RESULT.md`, `P05C_RESULT.md`, `P06_RESULT.md`, `P07_RESULT.md`, **`P1_RESULT.md`** |
| Audit (project-level) | `AUDIT.md` |
| Data | `data/h4_xfer`, `data/h4b_xfer`, `data/h6_xfer`, `data/p03_a_xfer`, `data/p03_b_xfer`, `data/p04_xfer`, `data/p02_common`, `data/p05_schema`, `data/p05b_geom`, `data/p05c_geom`, `data/p06_retention`, `data/p07_common`, `data/sub{1,2,3,3v1}_xfer`, `data/sub_common`, `data/sub_common_d1` |
| Results JSON | `runs/h4_results.json`, `runs/h4_base_500.json`, `runs/h5_results.json`, `runs/h5_base.json`, `runs/h6_results.json`, `runs/h6_base.json`, `runs/p03_analysis.json`, `runs/p04_analysis.json`, `runs/p04_mcnemar.json`, `runs/p02_analysis.json`, `runs/p05_analysis.json`, `runs/p05b_analysis.json`, `runs/p05c_analysis.json`, `runs/p06_analysis.json`, `runs/p07_analysis.json`, **`runs/p1_analysis.json`**, `runs/p1_base_status.json`, `runs/p1_digest.txt` |
| Ladder table | `python scripts/h6_ladder.py` |
| Analyses | `python scripts/p03_analyze.py --eval_dir runs/p03_eval`, `python scripts/p04_analyze.py --eval_dir runs/p04_eval`, `python scripts/p05_analyze.py --eval_dir runs/p05_eval`, `python scripts/p05b_analyze.py --eval_dir runs/p05b_eval`, `python scripts/p05c_analyze.py --eval_dir runs/p05c_eval`, `python scripts/p06_analyze.py --eval_dir runs/p06_eval`, `python scripts/p07_analyze.py --eval_dir runs/p07_eval`, **`python scripts/p1_analyze.py --eval_dir runs/p1_eval --eval_dir_d1 runs/p1_eval_d1 --out runs/p1_analysis.json`**, **`python scripts/screen_bases.py --measure`** (B9 base screen) |
| Headroom audit | `python scripts/context_audit.py` (backs both retractions; log in `runs/context_audit.log`) |
| Checkpoints | `runs/h{4,5,6}_cpt_s{1337,2024,7}/ckpt.pt`, `runs/p03_{a,b}_s{1337,2024,7}/ckpt.pt`, `runs/p04_cpt_s{1337,2024,7}/ckpt.pt`, `runs/p02_h45k_s{1337,2024,7}/ckpt.pt`, `runs/h5_cpt_s{9001,9002,9003}/ckpt.pt`, **`runs/observe1_s{911,5150,2718}_v20/ckpt.pt`**, **`runs/sub{1,2,3,3v1}_cpt_s{911,5150,2718}/ckpt.pt`** |

**Phase 0 is complete.** Its two remaining experiments — the retention battery
(**P0.6**) and the blocked-seed variance study (**P0.7**) — both ran under their
own pre-registrations, on fresh unburned rows, with one-shot reads. Phase 1
followed, and its verdict is below.

**Phase 1 (2026-11-16 → 2026-11-17) — registered, run, verdict INCONCLUSIVE.**
`P1_PREREG.json` was written before any Phase-1 data, row or checkpoint existed
(amended six times, A1–A6; A5/A6 govern void handling and were written before
the read). 12 arms = 4 subtraction curricula (`sub1` / `sub2` / `sub3` /
**`sub3v1`**, the joint-coverage arm) × 3 NEW OBSERVE-1 base checkpoints (seeds
911 / 5150 / 2718). The vocabulary grows 19→20 by **appending** `-` at id 19
(never re-sorting). The one-shot read is on one common row set
(`data/sub_common`, seed 20261123) plus a **demo-controlled** replication set
(`data/sub_common_d1`, seed 20261128). Artifacts: `P1_PREREG.json`,
`data/gen_sub.py`, `scripts/resize_vocab.py`, `scripts/run_p1_bases.py`,
`scripts/run_p1.py`, `eval/sub_eval.py`, `scripts/p1_analyze.py`,
`scripts/p1_tables.py`, `P1_RESULT.md`.

**Result:** two of three bases failed the registered post-resize bar (0.9000,
0.8780 vs 0.95), so the registered P1–P7 predictions are **n/a — not evaluated**
(1 valid base where the prereg needs ≥2). The exploratory all-12-arm readout is
**P1 shape FAIL 0/3**, confounded with base quality; on the one base that learned
subtraction (s911) the ordering replicates 0.000 → 0.006 → 0.804 but the d0
ceiling misses 0.90 by 9.6 pp, the d1 rung transfers +0.006 (addition: +0.620),
and the joint-coverage prediction replicates at 0.924 / 0.000 (161:0 discordant).
The gate, not the experiment, produced the inconclusive verdict; the corrected
gate is in `P1_RESULT.md` §7 and `AUDIT.md` §9.

---

## 8. Review status (2026-11-15)

Two adversarial reviews re-ran analyses on the saved checkpoints, and the full plan is
in `RESEARCH_PLAN.md`. What changed:

- **The H5 gate is a tie, not a pass.** A common-row re-score (shared 500-row probe set,
  seed 987654, now burned for confirmation) gives s2024 **0.776**, s1337 **0.502**, s7
  **0.580**: 0/3 seeds clear 0.80 on common rows, and 0.498/0.500 is one row on either
  side of the falsification line. Treat H5's growth gate as inconclusive.
- **The ladder ordering is real; the constants are not.** Common-row re-score:
  0.003 / 0.619 / 0.964 (vs 0.003 / 0.644 / 0.977 native). The d0−d1 gap survives a
  paired McNemar at p < 1e-22 per seed.
- **The mechanism story is under-determined.** "Leaky middle carry" is one seed's
  taxonomy; the dominant error is a **one-unit carry under-count** (96% of digit errors),
  the weak column varies by seed, and 18–44% of H5's errors are base-16 digit leakage.
  The candidate alternative is **carry-state coverage**, but its quantitative premise
  was overstated: like-for-like, H5's base-10 rows already had 16.2% carry-2 among
  carried columns vs 19.7% at test (the review's 8.4% was a fraction of all columns).
  Phase 0's factorial tests the strong version (zero carry-2 vs a 40% dose), not a
  1.2× density difference.
- **"Selection, not teaching" now has its sharp control.** P0.5 traced the response
  curve: ±1/±7/±50 answers ≤0.2 points, random ≤6.2, zeros −87.4 — and the
  *layout* is what kills (a wider demo answer field costs 0–87 points by seed;
  P0.5b). The 19-character `lead_zero` line that originally carried this claim
  exceeded the context block and is withdrawn. "Schema-conditioned retrieval" was
  the right idea with the wrong variable named; the load-bearing channel is
  **layout plus digit vocabulary**, not a schema flag.
- **k=0 is out of distribution**, so it cannot serve as a clean selection signature; the
  k=0-inclusive CPT arm is the fix. *(Resolved by P0.4: the k=0 floor survives
  in-distribution at 0.034–0.096.)*

None of these overturns the qualitative arc — CPT expands the prior, demos bind, depth
distance costs performance monotonically. They change the words, the constants, and
what the next experiments must control.

---

## 9. The decisive pair, resolved (P0.3 + P0.4, 2026-11-15)

The two registered Phase-0 mechanism experiments ran under `P03_PREREG.json` and
`P04_PREREG.json`, both written before any data was generated. Nine arms, 5,000
steps each, one-shot test reads on fresh rows (P0.3 seed 31337, P0.4 seed 31338),
$0. Full write-up: `P0_RESULT.md`.

**P0.3 — carry-state coverage is necessary.** At fixed run length 3, removing carry-2
from the prior takes carry-2 test rows to **0.000 / 0.000 / 0.000** while leaving the
all-1 rows **indistinguishable from H6** (+0.001, CI −0.009/+0.012). All 652
carry-2 rows across three seeds were lost, with zero discordant pairs in Arm A's
favour. Carry-2 enrichment at depth ≤2 (40% of carried columns, 2.5× H5's density)
gained **+0.154** on carry-2 rows (3/3) and **lost 0.111** on all-1 rows (0/3) — the
two factors compete for a fixed prior budget. G2's depth comparison passed (+0.316,
3/3, p ≈ 0) but its competence guard failed (B reached 0.675, not ≥0.80), so the
depth claim is reported as **necessary in this setup, not cleanly isolated**. The
registered decision-tree label was **`state_primary`**; the analysis script adds
`joint_necessity_guard_failed` for the branch the tree lacks. Both are reported
verbatim.

**P0.4 — `binding_survives`, 3/3 seeds.** With k=0 in the CPT stream, bare prompts
scored **0.034 / 0.046 / 0.096** against a 0.80 retirement threshold, while one demo
scored **0.610 / 0.736 / 0.784** — at *identical* exposure (k=0 and k=1 are each
1/7 of the stream; the 75% replay stream has no k=0 rows), paired McNemar p ≈ 1e-90.
Wrong-answer demos cost **≤0.002**; all-zero demos still collapsed (0.060–0.202).
So the demo block **specifies the task and triggers a weight-installed circuit**; its
arithmetic content is ignored. The "k=0 is an out-of-distribution artifact"
explanation is **retired**.

**P0.2 — `floor_survives`, 3/3 seeds (2026-11-16).** The H4 arm was re-trained at
the matched 5,000-step budget on the unchanged H4 data, and the whole ladder was
re-scored on one fresh common test set (2,000 rows per k, seed 20261117, zero
overlap against all 595,455 CPT training triples). Doubling the budget moved the
d2 floor by **+0.001** at k=6 (paired McNemar p = 1.0 at every k). The common-row
ladder is **0.005 / 0.620 / 0.967** at d2 / d1 / d0, both adjacent pairs 3/3
seeds at p ≤ 4e-31 — the review's exploratory burned-seed re-score
(0.003 / 0.619 / 0.964) replicates within 0.013 per rung. H5's ≥0.80 growth gate
is **confirmatorily failed** on fresh rows (max 0.778). Full write-up:
`P02_RESULT.md`.

**P0.5 — the trigger, taken apart (2026-11-16).** Seventeen demo-block conditions on
6 checkpoints × 600 fresh rows per family, under `P05_PREREG.json` (two amendments
before the read). Answer axis: ±1/±7/±50 = **+0.0/+0.1/+0.2 points**, shuffled
**+0.0**, random **−2.0 mean** (worst −6.2), zeros **−87.4** — with `0000` emitted
0/600 times, so degenerate content breaks the circuit without inducing copying.
Schema axis: `arity2` −71…−94 at 12 chars but only −2…−20 once padded to 16 chars;
`no_equals` catastrophic on 4/6. Base axis: base-9 demos give **0.004–0.029** on
queries with no `9` and **0.45–0.64** on queries containing a `9`. Four of eight
registered predictions passed. **Correction (§12 of that document):** the
`lead_zero` cell that produced the headline "3 extra chars → 1 correct digit" is a
**132-token prompt against a 128-token block** — truncated input, answer at the
context edge. That claim, M2 and P6's first conjunct are **withdrawn**; everything
else in the battery stands.

**P0.5b — the geometry ladder (2026-11-16).** 6 checkpoints × 14 cells × 600 fresh
rows (seed 20261119, zero overlap against 610,654 known triples), one variable
moved at a time. **Answer-field width is real and dose-like at k ≤ 3**: one leading
`0` costs 0.2–87.0 points by seed, two cost 0.0–87.0; seed 7 stays within **3.8**
where seeds 1337/2024 lose **38–87** — the two solution types replicate on a fresh
seed and a new manipulation. The k-axis is **majority-local**: the `ans_w5`
conditional penalty is flat within 5.2 points on 3/4 template-locked checkpoints,
with one +60-point exception at k = 6 on the checkpoint whose answer then starts at
token 120 (training max 118). **One cell is void**: `ans_w6` at k = 6 is a
126-token prompt with exactly 2 generation slots, and all six checkpoints emit
exactly 2 characters — the headroom, not a choice. P1 is therefore unscorable, and
**absolute position vs per-line local was left undecided**. Full write-up:
`P05B_RESULT.md`.

**P0.5c — headroom-controlled re-run (2026-11-16).** 6 checkpoints × 6 cells × 600
fresh rows (seed 20261120, zero overlap against 615,454 known triples), every prompt
≥16 tokens inside the block. **The two cap suspicions are confirmed**: `lead_zero`
at k = 5 emits 1-character outputs **0–1/600** (P1 PASS 6/6) and `ans_w6` at k = 5
emits 4-character outputs **600/600** (P2 PASS 6/6). So P0.5's one-character
collapse *and* P0.5b's two-character collapse were the harness, not the model.
**The boundary explanation, however, is falsified**: h5·1337's `ans_w5` conditional
penalty at k = 5 is **+96.1**, versus +95.7 at k = 6 and +35.7 at k = 1 — the jump
is already maximal at answer-start 102, 12 tokens inside the training maximum, with
26 slots of headroom (P4 FAIL). Width damage is flat k = 4 → 5 (largest move 6.5
points, recovering). P3 PASS 3/4; P5 FAIL 2/4 (seed 7 immune at +0.2/−4.3, the 2024
checkpoints at −8.2/−19.5). Full write-up: `P05C_RESULT.md`.

**P0.6 — the broad retention battery (2026-11-16).** 12 checkpoints (3 pre-CPT
OBSERVE-1 bases + 9 CPT arms) × 16 cells × 300 fresh rows (seed 20261121, zero
overlap against 791,081 known 2-operand triples, max prompt 112), 57,600 greedy
generations, 96 min GPU, $0. Two pre-row amendments, both forced by **measured**
exhaustion of the fresh-pair supply: the base sweep switched to the natural pair
mix, and base 3 was replaced by base 6 because **base 3's entire width-3 query
space (729 of 729 pairs) was consumed by the original 200k-row multi-base
training set** — a 300-row zero-reuse base-3 cell is mathematically impossible.
**All six registered predictions PASS** (P1 9/9, P2 9/9, P3 3/3, P4 12/12,
P5 12/12, P6 12/12). The k=0 floor is **exactly 0.0000** on all 9 arms and all 3
bases — the CPT curricula contained no bare prompts and the floor did not lift.
The base sweep and carry strata are unchanged (family-mean deltas +0.0…+2.0 and
+0.0…+6.3 — the 3-carry stratum *gains* ~6 pp in every family). **Wrong-answer
demos still cost nothing** (|Δ| ≤ 1.3 pp on 12/12 checkpoints), and capped
(≤1 carry) demos cost nothing either. **But the family-mean criteria hide a real
low-k regression**: the four only statistically significant losses in the whole
battery are `h4_cpt_s7` at k=1 (**−19.0 pp**, p = 3.2e-12), k=2 (−8.0, p =
8.4e-6), k=3 (−3.0, p = 0.0039) and `h6_cpt_s7` at k=1 (−6.3, p = 0.032). The
1337/2024 arms *gain* +8…+32 pp at k=1. So the prior single-cell claim
"retention 0.998–1.000" was true but saturated; the honest statement is **no
broad forgetting, plus one significant localized low-k loss on the seed-7 arms**.
Full write-up: `P06_RESULT.md`.

**P0.7 — blocked-seed variance decomposition at d1 (2026-11-16).** Three new H5
CPT arms (seeds 9001/9002/9003) — identical recipe, **only `--seed` differs** —
one per base checkpoint, scored on fresh common rows (seed 20261122, zero
overlap against 595,455 train triples). All three arms valid (C1 3/3), the
existing arms reproduce their historical k=6 within ±0.05 (C2 3/3: +0.032 /
+0.010 / −0.018), zero train overlap (C3 PASS). **Within-base SD 0.056 vs
between-base SD 0.128 (ratio 0.44) → registered verdict `mixed_undetermined`.**
The plan's hypothesis (CPT stochasticity dominates, within > 0.10) is **not
supported**. Structurally: blocks 1337 and 2024 reproduce to **+3.4 and −1.6 pp**
(neither significant, p = 0.060 / 0.332), while block 7 moves **+13.2 pp**
(p = 2.3e-11) and is ahead at **every** k from 1 to 6 — a different model, not a
noisier copy. Excluding block 7, the pooled within SD is 0.0188, i.e. below the
0.05 "base quality dominates" threshold. Signs are +/−/+, so there is **no
systematic second-run effect**. The corrected record: **the d1 spread is mostly
the starting checkpoint, plus one unstable base checkpoint** — and the seed-7
base is the same one P0.6 found to be the only significant regression site.
Full write-up: `P07_RESULT.md`.

**What changed in this document:** C1 is now *template plus base declaration* —
answer-field width is load-bearing **per line**, and the k-axis has no positional
component; P0.5's 19-character `lead_zero` headline is withdrawn as a context-cap
artifact, and P0.5b's boundary explanation of the h5·1337 exception is withdrawn
for the same reason one step earlier; C3 is a **two-factor joint-coverage rule with
a capacity trade-off**; C4's caveat is resolved (the k=0 floor was never a format
artifact); the ladder is budget-matched and its ordering is a confirmatory
common-row result. **P0.6 and P0.7 add two calibration facts to C2 and to the
variance story:** retention of the old task is **broad but not uniform** (no
forgetting at any family level, one significant low-k loss on the seed-7 arms,
and the k=0 floor still exactly zero), and the d1 seed spread is **mostly the
starting checkpoint rather than CPT stochasticity** (within-base SD 0.056 vs
between-base 0.128), with the seed-7 base checkpoint the one unstable starting
point in both experiments. The engineering recipe gained one item — *cover the
joint cells, at the deployment's mix* — and its demo-construction item is now
concrete: **keep the demo answer field the same width as deployment and the base
consistent, and do not worry about the demo answers' values (except that they
must not be degenerate)**. It gained one more: **treat the checkpoint, not the
recipe, as the unit of reproducibility — verify a given base checkpoint
reproduces before trusting a single arm from it.**
