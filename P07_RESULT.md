# P0.7 — blocked-seed variance decomposition at the d1 rung (2026-11-16)

**Status: COMPLETE.** Pre-registration: `P07_PREREG.json`, written before any
P0.7 row was generated and before any P0.7 CPT run was started.
**Kind:** train + eval. Three **new** CPT arms plus an eval-only read of the
three existing H5 arms.

**Verdict in one line: the registered decision rule returns
`mixed_undetermined` — within-base SD = 0.056 (vs between-base SD = 0.128,
ratio 0.44) — so the plan's hypothesis ("the 0.50–0.80 spread is CPT-run
variance, not base-checkpoint quality") is **not supported**; but the
decomposition is not uniform either: two of the three base checkpoints
reproduce to within 3.4 pp, and the entire within-base variance comes from the
**seed-7 block, whose second run moved +13.2 pp (p = 2.3 × 10⁻¹¹).**

---

## 1. Why this experiment exists

The H5 family produced three checkpoints whose d1-rung (k = 6) scores were
**0.498 / 0.800 / 0.634** — a 0.30 spread on the same recipe, the same
curriculum, the same step budget. Two explanations were on the table:

- **base quality** — the three pre-CPT OBSERVE-1 checkpoints differ in quality,
  and CPT amplifies or preserves that difference;
- **CPT stochasticity** — a second run from the *same* base checkpoint would
  land somewhere else, so the historical spread is not a stable property of
  any checkpoint.

The three arms are confounded: each arm has a different base **and** a
different CPT seed, so the historical data cannot separate the two. P0.7 uses
a **blocked design**: base checkpoint = block, two CPT runs per block, only
`--seed` differing.

## 2. What was run

| Block (base checkpoint) | Run A (existing) | Run B (new) | Only difference |
|---|---|---|---|
| 1337 | `h5_cpt_s1337` | **`h5_cpt_s9001`** | `--seed` |
| 2024 | `h5_cpt_s2024` | **`h5_cpt_s9002`** | `--seed` |
| 7 | `h5_cpt_s7` | **`h5_cpt_s9003`** | `--seed` |

The **frozen recipe**, identical to the existing H5 arms and verified from
their checkpoint metadata: `train/cpt_h4.py`, curriculum `data/h4b_xfer`
(≤ 2 carried columns), replay `data/observe1_xfer` at `replay_frac 0.75`,
5,000 steps, batch 128, lr 5e-4 cosine, warmup 100, grad clip 1.0, eval every
500 steps (limit 200), save every 1,000.

**Rows:** `data/p07_common`, fresh seed **20261122** — base 10, query **and**
demos all 3 columns carry, k = 0…6, 2,000 rows per k, first **500** scored.
Fresh because P0.2's rows (seed 20261117) had already been read on the existing
arms; P0.7 gets its own one-shot read.

**Cost:** 3 × CPT (1,132 / 1,480 / 1,334 s) + 6 × eval (1,838 s total) =
**5,784 s (96 min) GPU, $0** (local RTX 3050).

**Artifacts:** `P07_PREREG.json`, `data/gen_p02_common.py` (→ `data/p07_common`),
`train/cpt_h4.py`, `scripts/run_p07.py`, `eval/p03_eval.py`,
`scripts/p07_analyze.py`, `runs/p07_eval/*.json`, `runs/p07_analysis.json`.

## 3. Registered checks

| Check | Criterion | Result |
|---|---|---|
| **C1** arm validity | final `h4_val_exact` ≥ 0.80 **and** `replay_val_exact` ≥ 0.95 | **PASS 3/3** — s9001 0.815/0.980, s9002 0.925/0.960, s9003 0.945/0.965 |
| **C2** rows comparable | the three existing arms reproduce their historical k = 6 within ± 0.05 | **PASS 3/3** — new rows 0.530 / 0.810 / 0.616 vs historical 0.498 / 0.800 / 0.634 (diffs **+0.032 / +0.010 / −0.018**) |
| **C3** overlap | zero (a, b, c, base) overlap vs all six CPT training sets | **PASS** — 0 overlap vs **595,455** train triples (all seven k splits) |

No arm is void, no arm is dropped, no row set is reused.

## 4. The full ladder (secondary registered readout, all six arms)

Exact match, n = 500 per cell, binomial 95% CIs in `runs/p07_analysis.json`.

| Arm | k0 | k1 | k2 | k3 | k4 | k5 | **k6** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h5_cpt_s1337` | 0.0000 | 0.1560 | 0.3200 | 0.4620 | 0.4660 | 0.4660 | **0.5300** |
| `h5_cpt_s9001` | 0.0000 | 0.1760 | 0.4020 | 0.4620 | 0.5240 | 0.5140 | **0.5640** |
| `h5_cpt_s2024` | 0.0020 | 0.3740 | 0.6440 | 0.7400 | 0.8140 | 0.8220 | **0.8100** |
| `h5_cpt_s9002` | 0.0000 | 0.3000 | 0.6160 | 0.6960 | 0.7860 | 0.7640 | **0.7940** |
| `h5_cpt_s7` | 0.0040 | 0.2040 | 0.3980 | 0.5280 | 0.6000 | 0.5880 | **0.6160** |
| `h5_cpt_s9003` | 0.0040 | 0.4960 | 0.6420 | 0.7120 | 0.7480 | 0.7660 | **0.7480** |

Two observations that the k = 6 statistic alone hides:

1. **The block-7 difference is not a k = 6 artifact.** `h5_cpt_s9003` is ahead
   of `h5_cpt_s7` at *every* k from k = 1 upward (+29.2 pp at k = 1, +24.4 at
   k = 2, +18.4 at k = 3, +14.8 at k = 4, +17.8 at k = 5, +13.2 at k = 6). Two
   runs of the *same* recipe from the *same* base checkpoint produced two
   materially different models across the whole ladder.
2. **The ladder is not monotone for every arm.** `h5_cpt_s1337` and
   `h5_cpt_s9001` both flatten or dip between k = 4 and k = 5 (0.4660 →
   0.4660 and 0.5240 → 0.5140) and `h5_cpt_s2024` dips from k = 5 to k = 6
   (0.8220 → 0.8100). The d1 rung is not a clean saturation point.

## 5. The variance decomposition (primary registered statistic)

### 5.1 Per-block, paired on the same rows

| Block | Run A | Run B | signed Δ | McNemar b/c | p | SD of the pair | block mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1337 | 0.5300 | 0.5640 | **+0.034** | 45 / 28 | 0.060 | 0.0240 | 0.547 |
| 2024 | 0.8100 | 0.7940 | **−0.016** | 22 / 30 | 0.332 | 0.0113 | 0.802 |
| 7 | 0.6160 | 0.7480 | **+0.132** | 84 / 18 | **2.3 × 10⁻¹¹** | 0.0933 | 0.682 |

### 5.2 The registered components

| Quantity | Registered definition | Value |
|---|---|---|
| **within-base SD** | pooled SD of the two k = 6 scores inside each block: √(mean(SD_pair²)) | **0.056** |
| **between-base SD** | SD of the three block means | **0.128** |
| ratio (within / between) | | **0.44** |
| **Decision** | within < 0.05 → base quality; > 0.10 → CPT stochasticity; else mixed | **`mixed_undetermined`** |

The plan's hypothesis was "CPT-run variance dominates" (within > 0.10). The
measured within-base SD is **0.056** — *below* the 0.10 threshold, so the
hypothesis is **not supported**. It is also *above* the 0.05 threshold, so the
opposite reading ("base quality dominates") is **not supported either**. The
registered rule lands in its middle band and says so.

### 5.3 What the pooled statistic hides

The pooled within-base SD is the root-mean-square of the three per-block
spread estimates, so **one block can dominate it**. It does:

| | block 1337 | block 2024 | block 7 |
|---|---:|---:|---:|
| SD of the pair | 0.0240 | 0.0113 | **0.0933** |
| contribution to the pooled SD (SD_pair² / SS_w) | 12 % | 3 % | **86 %** |

**If block 7 alone is removed, the pooled within-base SD falls to 0.0188** —
comfortably below the 0.05 "base quality dominates" threshold. The structure is
therefore not "CPT is uniformly stochastic"; it is:

> **Base-checkpoint identity reproduces for two of the three bases (Δ = +3.4 and
> −1.6 pp, neither significant), and fails to reproduce for the third
> (Δ = +13.2 pp, p = 2.3 × 10⁻¹¹).**

### 5.4 Descriptive variance components (not a registered statistic)

For transparency, the standard two-way decomposition of the same six numbers,
reported **descriptively only** — the prereg deliberately claims no p-value for
the decomposition because n = 2 per block gives it 3 and 2 degrees of freedom:

- within-block mean square MS_w = 0.00314 (3 df), pooled SD 0.056;
- between-block mean square MS_b = 0.03255 (2 df), 10.4 × MS_w;
- the variance-component estimate (MS_b − MS_w) / 2 = 0.01471 → SD **0.121**,
  which agrees closely with the registered between-base SD of 0.128;
- the marginal SD of a single arm across all six is 0.122.

Both routes therefore agree: **between-base spread is roughly twice the
within-base spread**, and the within-base spread is concentrated in one block.
With 2 and 3 degrees of freedom these are wide, noisy estimates — they
localize the variance, they do not pin its size.

## 6. Falsification clauses

| Registered clause | Outcome |
|---|---|
| within-base SD < 0.05 → "base quality dominates" | **Not met** (0.056) — but met for the two-block subset (0.0188); reported, not re-interpreted |
| within-base SD > 0.10 → "CPT stochasticity dominates" | **Not met** (0.056) — the plan's hypothesis is **not supported** |
| between ≈ within (0.05 band) → "mixed" | **This is the registered verdict** |
| all three blocks agree in sign → report a systematic effect (CPT seed / run order) rather than variance | **Not met** — signs are **+ / − / +**. There is no systematic "second run is better" or "second run is worse" effect; block 7's +13.2 pp is not a run-order artifact |

## 7. What this settles — and what it does not

### 7.1 The historical spread was mostly the starting points

The original three arms (0.498 / 0.800 / 0.634) and the six-arm block means
(0.547 / 0.802 / 0.682) preserve the **same ordering and nearly the same
range**: block 2024 is the strong base, block 1337 the weak one, block 7 in
between. The between-base component (0.128) is **2.3× the within-base
component (0.056)**. So the plan's framing — "is the spread the base
checkpoints or the CPT run?" — resolves to: **mostly the base checkpoints, with
one base checkpoint that is not reproducible.**

### 7.2 The plan's hypothesis is falsified

`RESEARCH_PLAN.md` P0.7 predicted "the 0.50–0.80 spread is CPT-run variance,
not base-checkpoint quality". A within-base SD of 0.056 is below the
registered 0.10 threshold for that reading. The hypothesis is **withdrawn as
supported**; the plan's decision rule records `mixed_undetermined`, and the
corrected record is:

> The d1 spread is **primarily** a property of the starting checkpoint, with a
> **secondary, large, and localized** run-to-run instability that appears in one
> of the three bases (seed 7's OBSERVE-1 base).

### 7.3 The link to P0.6

P0.6 (the broad retention battery) found that the **seed-7 arms** were the only
ones that lost ground on the old 2-operand task (`h4_cpt_s7`: −19.0 pp at
k = 1, McNemar p = 3.2 × 10⁻¹²; `h6_cpt_s7`: −6.3 pp at k = 1, p = 0.032),
while the 1337 and 2024 arms gained. P0.7 independently finds that the
**seed-7 block is the one whose CPT run is not reproducible** (+13.2 pp between
two runs of the same recipe from the same base).

Two independent experiments, registered separately and run on disjoint row sets,
both single out the seed-7 base checkpoint. The natural hypothesis is that the
seed-7 OBSERVE-1 checkpoint sits in a less stable region of weight space — a
different solution basin that CPT can land in more than one way. **That is a
hypothesis, not a finding**: P0.7 measures where the variance lives, not why,
exactly as its prereg says. Testing it would need either more blocks (more
base checkpoints) or a direct measurement of the two solutions' geometry.

### 7.4 What P0.7 does not settle

- **Whether seed 7 is uniquely chaotic or whether 1337 and 2024 would also
  move with a third run.** n = 2 per block cannot answer this; two stable
  blocks are consistent with "stable" and with "stable in these two draws".
- **Whether the instability is in the base checkpoint or in the CPT recipe's
  interaction with it.** The design blocks on base but not on recipe; a
  recipe-blocked variant would be needed.
- **Whether the instability transfers to the H4/H6 families.** The prereg
  explicitly scoped P0.7 to H5.
- **Why block 7's second run was uniformly better across the ladder.** The
  new run is ahead at every k, which is more consistent with "a different,
  better solution" than with "a noisier version of the same one", but no
  mechanism is claimed.
- **The d1 rung is not the only rung.** This decomposition is registered at
  k = 6 only; the ladder in §4 shows block 7 differs at every k, but only k = 6
  carries a registered inference.

## 8. Cost and reproducibility

- **Cost:** 3 CPT runs + 6 evaluations = **5,784 s (96 min) GPU, $0**.
- **Reproducibility:** `python data/gen_p02_common.py --out_dir data/p07_common
  --test_seed 20261122` regenerates the rows (audit PASS, deterministic);
  `python scripts/run_p07.py` re-runs training and evaluation (resumable —
  existing checkpoints and eval JSONs are skipped); `python scripts/p07_analyze.py
  --eval_dir runs/p07_eval --out runs/p07_analysis.json` regenerates every
  number in this document.
- **Seeds burned by this experiment:** **20261122** (rows) and the CPT seeds
  **9001 / 9002 / 9003**. Prior burns stand: 1337, 7331, 4242, 987654, 121212,
  31337, 31338, 20261117, 20261118, 20261119, 20261120, 20261121. Phase-1 seeds
  **911 / 5150 / 2718 remain reserved and unused.**
