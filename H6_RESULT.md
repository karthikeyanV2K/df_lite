# H6 — Result: the exact-depth control passes everywhere, and the depth-distance ladder is complete

**Date:** 2026-11-14
**Pre-registration:** `H6_PREREG.json` (pilot amendment recorded before the test was read: the frozen 5,000-step budget passed as-is)
**Verdict in one line:** CPT on the natural 3-operand distribution solves the 3-carry
composition at **0.946 / 0.990 / 0.994** on the same seeds that scored **0.000 / 0.010 /
0.000** in H4 and **0.498 / 0.800 / 0.634** in H5 — every registered gate passed on
**3/3** seeds, and the depth-distance ladder is monotone for every seed.

---

## 1. What was tested

H6 is the **positive control** the H4/H5 ladder was missing, not a growth test: the
test composition is inside the CPT distribution **by design**.

| | Registered |
|---|---|
| CPT distribution | bases 3–16, natural carry mix up to **3 carry positions** (max for width 3) |
| Test distribution | base 10, **all three columns carry** (queries *and* demos), k = 0…6, **fresh seed 4242 rows** |
| Weights at test | frozen; no updates |
| Base checkpoints | the same three OBSERVE-1 seeds as H4/H5 — the comparison is paired by seed |

In the 100k train rows, **54.3% of queries and 54.3% of demo lines are at depth 3;
86.0% of rows contain at least one depth-3 demo** (H5 had 0% depth 3). Data audit
passed on the first generation with zero train/test overlap.

---

## 2. Pilot and budget

The seed-1337 pilot passed at the frozen budget — internal val **0.850**, hard
retention **0.998** at 5,000 steps — so the 8,000-step escape hatch was never used.
The amendment is recorded in `H6_PREREG.json`; the 3-carry test was not evaluated
during the pilot and was read once after all three seeds were trained.

---

## 3. Results

500 queries per condition, three seeds.

### Base control (pre-CPT, fresh test)

| Condition | s1337 | s2024 | s7 |
|---|---|---|---|
| k6 (3-carry, 6 demos) | **0.000** | **0.000** | **0.000** |
| retention (2-operand, 3-carry) | 0.958 | 0.954 | 1.000 |

### Registered gates — all pass, 3/3 seeds

| Gate | s1337 | s2024 | s7 | Registered | Outcome |
|---|---|---|---|---|---|
| **cpt_k6 (ceiling)** | **0.946** | **0.990** | **0.994** | ≥0.90 | **pass 3/3** |
| cpt_k0 | 0.002 | 0.000 | 0.004 | ≤0.20 | pass 3/3 |
| base_k6 | 0.000 | 0.000 | 0.000 | ≤0.20 | pass 3/3 |
| \|wrong − correct\| | 0.006 | 0.000 | 0.000 | ≤0.10 | pass 3/3 |
| in-distribution (≤3 carry) | 0.906 | 0.968 | 0.992 | ≥0.80 | pass 3/3 |
| retention | 0.998 | 0.998 | 0.998 | ≥0.80 | pass 3/3 |
| replication | — | — | — | ≥2/3 seeds | **pass 3/3** |

95% CIs at n=500: s1337 [0.926, 0.966], s2024 [0.981, 0.999], s7 [0.987, 1.000].
The ceiling gate clears with margin on every seed — including s1337, the seed that
fell short in H5.

### The k-curve

| k | s1337 | s2024 | s7 |
|---|---|---|---|
| 0 | 0.002 | 0.000 | 0.004 |
| 1 | 0.664 | 0.788 | 0.780 |
| 2 | 0.898 | 0.940 | 0.946 |
| 3 | 0.916 | 0.972 | 0.982 |
| 4 | 0.952 | 0.968 | 0.968 |
| 5 | 0.948 | 0.976 | 0.988 |
| **6** | **0.946** | **0.990** | **0.994** |

At exact depth, **one demo** already recovers 0.66–0.79. Compare H5, where six demos
at depth distance 1 recovered 0.50–0.80: **the prior's depth dominates the demo count.**

---

## 4. The depth-distance ladder (the headline)

k=6 exact match on the same test distribution shape, paired by seed:

| Seed | d2: CPT ≤1 carry (H4) | d1: CPT ≤2 carries (H5) | d0: CPT ≤3 carries (H6) |
|---|---|---|---|
| s1337 | 0.000 | 0.498 | **0.946** |
| s2024 | 0.010 | 0.800 | **0.990** |
| s7 | 0.000 | 0.634 | **0.994** |
| **mean** | **0.003** | **0.644** | **0.977** |

Monotone for every seed, with the same base checkpoints and evaluation. **Budget
caveat:** H5/H6 used 5,000 steps; H4 used 3,000, so the d2 rung is not budget-matched
(a post-hoc common-row re-score gives 0.003 / 0.619 / 0.964; see `RESEARCH_PLAN.md`
P0.2). Two conclusions fall out directly:

1. **H5's shortfall was extrapolation strength, not task difficulty.** The
   `exact_depth_also_hard` falsification branch did not fire: exact-depth training
   reaches 0.95+ on every seed, including the weak one. The depth-3 composition was
   never the bottleneck — the distance was.
2. **The growth-loop claim is now bounded quantitatively.** Offline CPT must place the
   prior **within one carry** of the deployment composition. Exact depth ≈ solved.
   One below ≈ 0.64 with seed variance 0.50–0.80. Two below ≈ floor.

---

## 5. Diagnostics on the held-out test

`test_k6`, 500 queries, `scripts/diagnose_h4.py` (p0 = leading digit, p3 = units):

| Checkpoint | exact | format valid | p0 | p1 | p2 | p3 |
|---|---|---|---|---|---|---|
| s1337 | 0.946 | **1.000** | 1.000 | 0.970 | 0.968 | 1.000 |
| s2024 | 0.990 | **1.000** | 1.000 | 0.990 | 1.000 | 1.000 |
| s7 | 0.994 | **1.000** | 0.998 | 0.994 | 1.000 | 0.998 |

Format validity is **1.000** on every seed — versus 0.84–0.92 in H5 and 0.32–0.45 in
H4. The middle columns, the site of H5's leaky carry, are at 0.97–1.00: the leak is a
property of the depth-distance-1 circuit, not of the task.

### Demo-content controls

| Demo content | s1337 | s2024 | s7 |
|---|---|---|---|
| correct (3-carry) | 0.946 | 0.990 | 0.994 |
| wrong answers | 0.952 | 0.990 | 0.994 |
| capped (≤2 carry) | 0.954 | 0.992 | 0.992 |
| zeros | 0.098 | 0.182 | 0.102 |

The same selection signature as H4/H5, now at ceiling: wrong answers and shallow demos
are as good as full ones, zeros collapse, k=0 is 0.000–0.004. The demos bind the
format; the weights carry the skill.

---

## 6. What this means

**What survives:**

- The first end-to-end pass of the growth loop's both halves at matched depth: CPT
  adds the composition (in-distribution 0.906–0.992) without destroying the old skill
  (retention 0.998 on every seed), and observation binds it at deployment (k=6
  0.946–0.994, k=1 already 0.66–0.79).
- The selection interpretation, again, at ceiling: demo answers and demo depth are
  irrelevant; demo presence is not.
- A clean quantitative boundary for prior expansion: the depth-distance ladder
  **0.977 / 0.644 / 0.003** at distances **0 / 1 / 2**.

**What does not survive:**

- The "depth-3 is intrinsically hard" reading of H5. Falsified by H6 at the same
  budget on the same seeds.
- Any temptation to call H5 a failure of the growth loop. It was a measurement of the
  one-carry extrapolation cost, and H6 supplies the denominator.

**Honest caveats:**

- H6's test composition is in the CPT distribution. This is a **control**, and the
  growth demonstration at exact depth would be trivial; the non-trivial growth result
  remains H5's partial extrapolation. The prereg says this explicitly.
- The k=1 jump (0.66–0.79 from a single demo) and the k=0 floor jointly mean the
  in-context channel is doing format binding, not skill transfer. That is the
  selection claim working as intended, but it also means the demos' contribution
  saturates fast — the weights do the work.
- Three seeds at 3.2M params. The seed spread at depth distance 1 (0.50–0.80) is
  unresolved; H6 does not address it.

---

## 7. Next (new pre-registration required)

The ladder is complete for one architecture at one scale. The two open questions:

- **Seed variance at depth distance 1:** 5 fresh seeds on the H5 curriculum to map the
  k=6 distribution (is 0.50–0.80 the spread, or was one of the three unlucky?).
- **Scale:** rerun the ladder at 44M. If the depth-distance-1 rung rises with
  capacity, the boundary is a scale-dependent property, not a law.

Neither is a re-read of any existing test. Both need a new pre-registration.

---

## 8. Reproduce

```powershell
cd X:\Ai\df_lite

# data (already generated; audit PASS; fresh test seed 4242)
python data/gen_h4.py --out_dir data/h6_xfer `
  --max_carries_train 3 --max_carries_indist 3 `
  --n_train 100000 --n_val 5000 --n_test 2000 --seed 4242

# CPT (frozen budget; seed 1337 is the pilot checkpoint)
python train/cpt_h4.py `
  --ckpt kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
  --h4 data/h6_xfer --replay data/observe1_xfer `
  --steps 5000 --batch_size 128 --lr 5e-4 --replay_frac 0.75 `
  --seed 1337 --out runs/h6_cpt_s1337

# base control
python eval/h4_eval.py --ckpts base1337=kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
  --data data/h6_xfer --observe1 data/observe1_xfer --limit 500 --demo_cap 2 `
  --out runs/h6_base.json

# held-out test (read once, after all seeds trained)
python eval/h4_eval.py `
  --ckpts s1337=runs/h6_cpt_s1337/ckpt.pt `
          s2024=runs/h6_cpt_s2024/ckpt.pt `
          s7=runs/h6_cpt_s7/ckpt.pt `
  --data data/h6_xfer --observe1 data/observe1_xfer `
  --limit 500 --demo_cap 2 --out runs/h6_results.json

# ladder summary
python scripts/h6_ladder.py
```
