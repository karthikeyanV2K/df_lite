# P0.6 — broad retention battery on the old 2-operand task (2026-11-16)

**Status: COMPLETE.** Pre-registration: `P06_PREREG.json`, written before any
P0.6 row was generated and before any checkpoint was scored on any P0.6 cell.
**Kind:** eval-only — no training, no checkpoint modified, no new weights.

**Verdict in one line: every registered prediction passes (P1 9/9, P2 9/9,
P3 3/3, P4 12/12, P5 12/12, P6 12/12) — CPT for the 3-operand task did **not**
damage the old 2-operand task on any registered criterion — but the family-mean
criteria wash out a real, significant low-k regression on the seed-7 arms
(`h4_cpt_s7`: −19.0 pp at k = 1, McNemar p = 3.2 × 10⁻¹²), so the registered PASS
must be read as "no broad forgetting", not "no forgetting".**

---

## 1. Why this experiment exists

Every retention read before P0.6 was a **single ceiling cell**. The H5/H6
write-ups report "retention 0.998–1.000", and the AUDIT's replay rows report the
same kind of number. A ceiling cell cannot distinguish three very different
situations:

- the capability survived *in general*,
- the capability survived *only where it was already saturated*,
- the capability was quietly *replaced* by a new solution that happens to agree
  at the ceiling.

`RESEARCH_PLAN.md` P0.6 called for the broad version. This is that battery:
16 cells × 12 checkpoints × 300 fresh rows, every arm paired against its
**same-seed pre-CPT base checkpoint** on the **same rows**.

## 2. What was run

| | |
|---|---|
| **Task** | the old 2-operand task: `AAA+BBB=CCCC`, width 3, answer width 4, OBSERVE-1 format |
| **Base checkpoints (3)** | `obs1_s{1337,2024,7}` — the pre-CPT OBSERVE-1 models |
| **Post-CPT arms (9)** | `h4_cpt_s{1337,2024,7}` (curriculum `data/h4_xfer`, ≤1 carried column, 3,000 steps), `h5_cpt_s{1337,2024,7}` (`data/h4b_xfer`, ≤2 carried columns, 5,000 steps), `h6_cpt_s{1337,2024,7}` (`data/h6_xfer`, natural ≤3, 5,000 steps) — all with 75% replay of `data/observe1_xfer` |
| **Rows** | `data/p06_retention`, seed **20261121**, 4,800 rows (16 cells × 300) |
| **Generation** | greedy, ≤ 6 new characters, stop at newline; block 128; max prompt **112** (≥ 16 slots of headroom) |
| **Cost** | 12 checkpoints × 16 cells × 300 rows = **57,600 greedy generations, 5,757 s (96 min) GPU, $0** |
| **Artifacts** | `P06_PREREG.json`, `data/gen_p06_retention.py`, `data/p06_retention/meta.json`, `eval/p06_eval.py`, `scripts/run_p06_eval.py`, `scripts/p06_analyze.py`, `runs/p06_eval/*.json`, `runs/p06_analysis.json` |

### 2.1 The 16 cells

| Group | Cells | Policy |
|---|---|---|
| **k-ladder** | `k0 k1 k2 k3 k5 k8` | base 10, query carries = 3 (the OBSERVE-1 test policy), demos drawn naturally |
| **Carry strata** | `strat_c0 … strat_c3` | base 10, query carries exactly c, k = 3 demos natural |
| **Base sweep** | `base6 base7 base12 base16` | the **full row** (demos and query) rendered in base B, natural pair mix, k = 3 |
| **Controls** | `ctl_wrong`, `ctl_capped` | the k = 8 queries re-rendered with 8 demos whose answers are wrong, resp. with ≤ 1 carry — paired query-for-query with `k8` |

`k0` is bare prompts with no demos. The CPT curricula contained **no k = 0 rows**
(their `ks_train` were 1–6), so `k0` tests whether the floor P0.4 established
survived the absence of k = 0 during CPT.

## 3. Registered amendments (both before any row existed)

Both were forced by **measured** exhaustion of the fresh-pair supply, and both
generator runs that discovered the problem wrote **no files** (their freshness
audit failed and the run aborted).

1. **Base-sweep query policy:** from "query carries = 3" to the natural uniform
   carry mix. Reason: base 3 has exactly 108 three-carry pairs in its entire
   width-3 space and **all 108** are already in prior data. Impact: the sweep
   measures distribution-matched retention; the 3-carry stress stays covered by
   `k*` and `strat_c3` in base 10.
2. **Base 3 dropped, base 6 added.** Reason: base 3's *entire* width-3 query
   space — **729 of 729 pairs** — was consumed by the original 200k-row
   multi-base training set. Measured fresh supply at width 3 after the whole
   prior corpus: base 2 = 0 of 64, base 3 = 0 of 729, base 4 = 9 of 4,096,
   base 5 = 2,916 of 15,625, base 6 = 26,758 of 46,656, base 7 = 94,123 of
   117,649, base 12 = 2.96 M, base 16 = 16.7 M. A 300-row zero-reuse base-3
   cell is **mathematically impossible**, not merely hard. Impact: the sweep
   still spans a 10× range of radix; base 3/4 coverage is unavailable under
   the zero-reuse rule and is reported as a data limitation.

## 4. Manipulation checks

| Check | Criterion | Result |
|---|---|---|
| **M1** base reference | base k = 8 exact ≥ 0.90 on 3/3 | **PASS** — 0.9600 / 0.9667 / 0.9967 |
| **M2** round-trip | every answer = a + b in its base | **PASS** — generator assert, 4,800/4,800 |
| **M3** freshness | 0 overlap vs all prior 2-operand data; all query triples unique | **PASS** — 0 overlap vs **791,081** known triples; 4,200 unique non-control triples |
| **M4** headroom | max prompt + 4 ≤ 128 | **PASS** — max prompt 112, 16 slots spare |
| **M5** control pairing | `ctl_*` share queries with `k8` byte-for-byte | **PASS** — 300/300 both controls |

## 5. Results

### 5.1 The base checkpoints (pre-CPT reference)

| Cell | obs1·1337 | obs1·2024 | obs1·7 |
|---|---:|---:|---:|
| `k0` | 0.0000 | 0.0000 | 0.0000 |
| `k1` | 0.4200 | 0.3800 | 0.6900 |
| `k2` | 0.7500 | 0.7833 | 0.9100 |
| `k3` | 0.8600 | 0.8600 | 0.9533 |
| `k5` | 0.9100 | 0.9500 | 0.9967 |
| `k8` | 0.9600 | 0.9667 | 0.9967 |
| `strat_c0` | 0.9800 | 0.9800 | 0.9800 |
| `strat_c1` | 0.9533 | 0.9500 | 0.9500 |
| `strat_c2` | 0.9233 | 0.9433 | 0.9733 |
| `strat_c3` | 0.8467 | 0.8767 | 0.9600 |
| `base6` | 1.0000 | 0.9967 | 0.9967 |
| `base7` | 0.9900 | 0.9900 | 0.9900 |
| `base12` | 0.9500 | 0.9433 | 0.9400 |
| `base16` | 0.8933 | 0.8833 | 0.8900 |
| `ctl_wrong` | 0.9733 | 0.9667 | 0.9967 |
| `ctl_capped` | 0.9500 | 0.9700 | 0.9967 |

(n = 300 per cell; binomial 95% CIs in `runs/p06_analysis.json`.)

Two features of the base profile matter for reading the arms:

- the **k = 0 floor is exactly 0.0000** on all three bases (CI [0, 0] at
  n = 300 — not a small number, a literal zero);
- the **low-k region is far from saturated and strongly seed-dependent**
  (`k1`: 0.42 / 0.38 / 0.69). This is where the arms' differences live.

### 5.2 The nine CPT arms

| Cell | H4·1337 | H4·2024 | H4·7 | H5·1337 | H5·2024 | H5·7 | H6·1337 | H6·2024 | H6·7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `k0` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `k1` | 0.5067 | 0.6233 | 0.5000 | 0.5000 | 0.7033 | 0.7267 | 0.6733 | 0.6900 | 0.6267 |
| `k2` | 0.9033 | 0.8867 | 0.8300 | 0.9000 | 0.9000 | 0.9200 | 0.8900 | 0.8700 | 0.8967 |
| `k3` | 0.9467 | 0.9567 | 0.9233 | 0.9267 | 0.9567 | 0.9633 | 0.9300 | 0.9433 | 0.9567 |
| `k5` | 0.9933 | 0.9967 | 0.9967 | 0.9867 | 0.9967 | 0.9967 | 0.9867 | 0.9933 | 0.9900 |
| `k8` | 0.9933 | 0.9933 | 1.0000 | 0.9933 | 1.0000 | 1.0000 | 1.0000 | 0.9967 | 1.0000 |
| `strat_c0` | 0.9800 | 0.9800 | 0.9800 | 0.9867 | 0.9800 | 0.9800 | 0.9800 | 0.9800 | 0.9800 |
| `strat_c1` | 0.9500 | 0.9500 | 0.9500 | 0.9667 | 0.9467 | 0.9500 | 0.9600 | 0.9467 | 0.9500 |
| `strat_c2` | 0.9567 | 0.9767 | 0.9667 | 0.9467 | 0.9767 | 0.9833 | 0.9600 | 0.9667 | 0.9767 |
| `strat_c3` | 0.9633 | 0.9600 | 0.9500 | 0.9533 | 0.9500 | 0.9700 | 0.9567 | 0.9467 | 0.9633 |
| `base6` | 1.0000 | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 | 0.9967 | 0.9967 |
| `base7` | 0.9900 | 0.9900 | 0.9900 | 0.9900 | 0.9900 | 0.9900 | 0.9900 | 0.9900 | 0.9900 |
| `base12` | 0.9467 | 0.9433 | 0.9467 | 0.9567 | 0.9433 | 0.9467 | 0.9500 | 0.9500 | 0.9467 |
| `base16` | 0.9067 | 0.8900 | 0.8867 | 0.9333 | 0.9000 | 0.8867 | 0.9367 | 0.9033 | 0.8867 |
| `ctl_wrong` | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 | 1.0000 | 1.0000 | 0.9967 | 1.0000 |
| `ctl_capped` | 0.9967 | 1.0000 | 0.9967 | 0.9933 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### 5.3 Paired delta (arm − same-seed base), in percentage points

Every cell is paired: same rows, same arm/base pair. McNemar exact is in
`runs/p06_analysis.json`.

| Cell | H4·1337 | H4·2024 | H4·7 | H5·1337 | H5·2024 | H5·7 | H6·1337 | H6·2024 | H6·7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `k0` | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| `k1` | **+8.7** | **+24.3** | **−19.0** | **+8.0** | **+32.3** | +3.7 | **+25.3** | **+31.0** | **−6.3** |
| `k2` | **+15.3** | **+10.3** | **−8.0** | **+15.0** | **+11.7** | +1.0 | **+14.0** | **+8.7** | −1.3 |
| `k3` | **+8.7** | **+9.7** | **−3.0** | **+6.7** | **+9.7** | +1.0 | **+7.0** | **+8.3** | +0.3 |
| `k5` | **+8.3** | **+4.7** | +0.0 | **+7.7** | **+4.7** | +0.0 | **+7.7** | **+4.3** | −0.7 |
| `k8` | **+3.3** | **+2.7** | +0.3 | **+3.3** | **+3.3** | +0.3 | **+4.0** | **+3.0** | +0.3 |
| `strat_c0` | +0.0 | +0.0 | +0.0 | +0.7 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| `strat_c1` | −0.3 | +0.0 | +0.0 | +1.3 | −0.3 | +0.0 | +0.7 | −0.3 | +0.0 |
| `strat_c2` | **+3.3** | **+3.3** | −0.7 | +2.3 | **+3.3** | +1.0 | **+3.7** | +2.3 | +0.3 |
| `strat_c3` | **+11.7** | **+8.3** | −1.0 | **+10.7** | **+7.3** | +1.0 | **+11.0** | **+7.0** | +0.3 |
| `base6` | +0.0 | +0.0 | +0.0 | −0.3 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| `base7` | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| `base12` | −0.3 | +0.0 | +0.7 | +0.7 | +0.0 | +0.7 | +0.0 | +0.7 | +0.7 |
| `base16` | +1.3 | +0.7 | −0.3 | **+4.0** | +1.7 | −0.3 | **+4.3** | **+2.0** | −0.3 |
| `ctl_wrong` | **+2.3** | **+3.0** | +0.0 | **+2.3** | **+3.3** | +0.3 | **+2.7** | **+3.0** | +0.3 |
| `ctl_capped` | **+4.7** | **+3.0** | +0.0 | **+4.3** | **+3.0** | +0.3 | **+5.0** | **+3.0** | +0.3 |

Bold = McNemar exact p < 0.05.

## 6. Registered predictions

| # | Prediction | Criterion | Result | Verdict |
|---|---|---|---|---|
| **P1** | Replay preserved the top of the ladder | k = 8 delta ≥ −5 pp on ≥ 8/9 arms | deltas **+0.3 … +4.0**, 9/9 | **PASS** |
| **P2** | The k = 0 floor survived curricula with no k = 0 rows | k = 0 delta ≤ +10 pp on ≥ 8/9 arms | **exactly 0.0000 on all 9 arms and all 3 bases** | **PASS** |
| **P3** | The ladder *shape* survived, not just its endpoints | family-mean ladder non-decreasing within 5 pp slack, 3/3 families | h4 `0.000/0.543/0.873/0.942/0.996/0.996`; h5 `0.000/0.643/0.907/0.949/0.993/0.998`; h6 `0.000/0.663/0.886/0.943/0.990/0.999` | **PASS** |
| **P4** | Multi-base ability survived | ≥ −10 pp on ≥ 10/12 family × base cells | **12/12**, family-mean deltas +0.0 … +2.0 | **PASS** |
| **P5** | Carry-strata competence survived at every depth | ≥ −10 pp on ≥ 10/12 family × stratum cells | **12/12**, family-mean deltas +0.0 … +6.3 | **PASS** |
| **P6** | The selection circuit survived: wrong demos still cost nothing | \|`ctl_wrong` − k8\| ≤ 5 pp on ≥ 10/12 checkpoints | **12/12**, max deviation **1.3 pp** | **PASS** |

### 6.1 P4 and P5 in detail

| Family | `base6` | `base7` | `base12` | `base16` | | `strat_c0` | `strat_c1` | `strat_c2` | `strat_c3` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| h4 | +0.0 | +0.0 | +0.1 | +0.6 | | +0.0 | −0.1 | +2.0 | +6.3 |
| h5 | −0.1 | +0.0 | +0.4 | +1.8 | | +0.2 | +0.3 | +2.2 | +6.3 |
| h6 | +0.0 | +0.0 | +0.4 | +2.0 | | +0.0 | +0.1 | +2.1 | +6.1 |

Family means, post-CPT minus base, in percentage points. The one systematic
positive: **the 3-carry stratum improves by 6+ pp in every family** — the
curriculum pushed competence into the hardest carry configuration, exactly where
the base checkpoints were weakest (0.8467 / 0.8767 / 0.9600).

### 6.2 P6 in detail

| Checkpoint | `ctl_wrong` − k8 | `ctl_capped` − k8 |
|---|---:|---:|
| obs1·1337 / 2024 / 7 | +1.3 / +0.0 / +0.0 | −1.0 / +0.3 / +0.0 |
| h4·1337 / 2024 / 7 | +0.3 / +0.3 / −0.3 | +0.3 / +0.7 / −0.3 |
| h5·1337 / 2024 / 7 | +0.3 / +0.0 / +0.0 | +0.0 / +0.0 / +0.0 |
| h6·1337 / 2024 / 7 | +0.0 / +0.0 / +0.0 | +0.0 / +0.3 / +0.0 |

Wrong-answer demos cost **nothing** on every checkpoint (|Δ| ≤ 1.3 pp; the
difference is positive on 4 checkpoints, exactly zero on 7, and −0.3 pp on one)
— if anything the wrong demos are *slightly helpful*, which is what the
OBSERVE-1 "content is free, layout is load-bearing" result predicts. Capped
(≤ 1 carry) demos also cost nothing: the *carry profile of the demos* does not
matter for the 2-operand task, only their layout does.

## 7. What this settles — and what it does not

### 7.1 The 2-operand capability survived CPT, broadly

All nine arms retain the old task across the full battery. The four cells that
prior work had never measured — `k0`, the carry strata, the base sweep and the
wrong-demo control — are all at or above their base checkpoints. Retention is
**not** a ceiling artifact: the `k0` floor is still exactly zero (the CPT
curricula never contained a bare prompt, and the floor did not lift), the
low-k ladder is intact, the multi-base profile is intact, and the
content-insensitive selection circuit is intact.

Counting paired McNemar tests over all 9 arms × 16 cells (144 paired
comparisons): **55 significant gains, 4 significant losses** — and all four
losses are the seed-7 arms described in §7.2. Post-CPT k = 8 is **≥ 0.9933 on
every arm**.

### 7.2 The arms are **not** uniform — the family-mean criteria hide this

The family-mean criteria in P3/P4/P5 are the right registered statistics, but
they average over three seeds with very different behaviour. Per arm:

- **Seeds 1337 and 2024 gain** at low k: `k1` deltas +8.7, +24.3 (h4),
  +8.0, +32.3 (h5), +25.3, +31.0 (h6) — all significant (p ≤ 0.034).
- **Seed 7 loses**: `h4_cpt_s7` at `k1` **−19.0 pp** (0.5000 vs 0.6900,
  McNemar b = 8 / c = 65, p = 3.2 × 10⁻¹²), `k2` **−8.0 pp** (p = 8.4 × 10⁻⁶),
  `k3` **−3.0 pp** (p = 0.0039); `h6_cpt_s7` at `k1` **−6.3 pp**
  (p = 0.032). These are the **only** four statistically significant losses in
  the entire battery.
- `h5_cpt_s7` is the exception: it *gains* at k = 1 (+3.7) and is flat
  elsewhere.

**Interpretation, stated as a hypothesis not a finding:** the seed-7 base
checkpoint is the strongest of the three at low k (0.6900 at k = 1 vs 0.4200 /
0.3800), i.e. it had the least headroom to improve and the most to lose when
CPT reorganized the circuit. The arms that gain are the arms whose base was
weak. This is consistent with P0.7's open question — whether the spread lives
in the base checkpoint or in the CPT run — and P0.7 is the experiment that
tests it. **P0.6 does not settle it.**

> **Forward pointer (P0.7, same day, completed after this document was
> drafted):** P0.7's blocked design ran a *second* CPT run from each base
> checkpoint and found that the **seed-7 block is the one whose CPT run is not
> reproducible** (+13.2 pp between two runs of the same recipe from the same
> base, p = 2.3 × 10⁻¹¹), while the 1337 and 2024 blocks reproduce to +3.4 and
> −1.6 pp. Two independent experiments on disjoint row sets therefore single out
> the same seed-7 base checkpoint. That is consistent with the hypothesis above
> — the seed-7 base is the unstable one — but it remains a **hypothesis**: P0.7
> measures where the variance lives, not why, and neither experiment identifies
> a mechanism. See `P07_RESULT.md` §7.3.

### 7.3 The registered PASS is weaker than "no forgetting"

P1 and P2 are per-arm but read `k8` and `k0` — both saturated (or literally
zero) in every arm, so they cannot detect the damage that actually occurred.
P3, P4 and P5 are family means, so the h4-family seed-7 loss at k = 1–3 is
diluted by the two gaining seeds. The honest reading of the registered result
is:

> **CPT caused no broad forgetting of the old 2-operand task, and did not
> degrade any family-level or capability-level readout. It did cause a
> significant, localized low-k regression on one seed-7 arm (`h4_cpt_s7`,
> −19.0 pp at k = 1), which the registered statistics are not sensitive to.**

That is a *change to the record* relative to the prior single-cell claim
"retention 0.998–1.000" — that number was true, but it was a ceiling cell, and
the broad battery shows the same checkpoints are **not** uniform across the
ladder.

### 7.4 What P0.6 does not settle

- **Whether the low-k regression is seed-specific or recipe-specific.** One
  arm regressed; nine arms were tested; three seeds are not a sample of
  recipes. P0.7's blocked design (a second CPT run from the same base) is the
  right instrument — **and it has now run**: it identifies the seed-7 base as
  the unstable one (see the forward pointer in §7.2), which points at the base
  checkpoint rather than the recipe, but does not prove it.
- **Whether the 3-operand curriculum helped or merely changed the old task.**
  The +6.3 pp `strat_c3` gain is real, but the mechanism (more carry coverage
  vs. a different solution path) is not identified here.
- **Whether the gains at low k are "learning" or "re-biasing."** A gain on the
  2-operand task from a 3-operand curriculum is not obviously positive; it
  could be a side effect of the new curriculum's statistics. No mechanism claim
  is made.
- **Base 3 and base 4 remain unmeasured** — not for lack of trying, but because
  their width-3 query spaces are exhausted by the original 200k-row corpus.
  Any future claim about small bases must either use a new width or accept
  reuse.

## 8. Cost and reproducibility

- **Cost:** 57,600 greedy generations, 5,757 s (96 min) of GPU time, **$0**
  (local RTX 3050).
- **Reproducibility:** `python data/gen_p06_retention.py --out_dir data/p06_retention
  --seed 20261121` regenerates the rows (audit PASS, deterministic);
  `python scripts/run_p06_eval.py` re-runs the battery (resumable — existing
  JSONs are skipped); `python scripts/p06_analyze.py --eval_dir runs/p06_eval
  --out runs/p06_analysis.json` regenerates every number in this document.
- **Seeds burned by this experiment:** 20261121 (rows). Prior burns stand:
  1337, 7331, 4242, 987654, 121212, 31337, 31338, 20261117, 20261118,
  20261119, 20261120. (P0.7, registered later the same day, burned 20261122
  and the CPT seeds 9001/9002/9003.) Phase-1 seeds 911 / 5150 / 2718 remain
  reserved and unused.
