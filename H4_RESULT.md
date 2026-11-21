# H4 — Result: the operation transferred, the composition did not

**Date:** 2026-11-14
**Pre-registration:** `H4_PREREG.json` (one amendment, recorded before the held-out test was read)
**Verdict in one line:** offline CPT added 3-operand addition at ≤1 carry, but it did not add
the 3-carry composition, and six in-context demos could not select what the prior lacked.

---

## 1. What was tested

Target: `AAA+BBB+CCC=DDDD` in base B.

| | Registered |
|---|---|
| CPT distribution | bases 3–16, at most **1 carry position**, 100k rows |
| Test distribution | base 10, **all three columns carry**, k = 0…6 demos |
| Weights at test | frozen; no updates |
| Base control | the pre-CPT checkpoint on the same test |

The hypothesis was: CPT adds the 3-operand **operation** to the prior; the demos then
**select** the 3-carry **composition** at deployment. The pre-CPT base model scored
**0.000** on every 3-operand condition, so the operation was genuinely outside the prior.

---

## 2. The budget amendment

The first CPT attempt used lr 1e-4, 2,000 steps, 50% replay. It did not learn the task:
in-distribution exact was **0.04** after 1,000 steps, and even a 2,000-row overfit reached
only 0.034 on the 5k val.

Diagnosis:

| Control | Result | Reading |
|---|---|---|
| One row, lr 1e-3, 500 steps | loss **0.0000**, exact **1.000** | the CPT loop and loss mask are correct |
| 2k rows, 3-digit, lr 1e-4 | 5k-val **0.034** | optimization budget too small |
| 2k rows, 3-digit, lr 1e-3 | train **1.000**, 5k-val **0.756** | the operation is learnable |
| Full data, lr 5e-4, 75% replay, 3,000 steps | h4-val **0.845**, retention **1.000** | pilot passes both in-distribution gates |

The budget was frozen at **3,000 steps × batch 128, lr 5e-4, 75% replay**, and the
amendment was written to `H4_PREREG.json` before any held-out test condition was read.
The test was evaluated only after all three seeds were trained.

---

## 3. Results

500 queries per condition, three seeds.

### Base control (pre-CPT)

| Condition | s1337 | s2024 | s7 |
|---|---|---|---|
| k6 (3-carry, 6 demos) | **0.000** | **0.000** | **0.000** |
| k0 | 0.000 | 0.000 | 0.000 |
| in-distribution (≤1 carry) | 0.000 | 0.002 | 0.002 |
| retention (2-operand, 3-carry) | 0.958 | 0.954 | 1.000 |

### CPT

| Condition | s1337 | s2024 | s7 | Gate | Outcome |
|---|---|---|---|---|---|
| cpt k0 | 0.000 | 0.000 | 0.000 | ≤0.20 | **pass** |
| cpt k1 | 0.002 | 0.000 | 0.002 | — | — |
| cpt k2 | 0.006 | 0.002 | 0.002 | — | — |
| cpt k3 | 0.002 | 0.000 | 0.000 | — | — |
| cpt k4 | 0.000 | 0.000 | 0.000 | — | — |
| cpt k5 | 0.000 | 0.002 | 0.000 | — | — |
| **cpt k6** | **0.000** | **0.010** | **0.000** | ≥0.80 | **FAIL** |
| cpt k6, wrong answers | 0.000 | 0.010 | 0.000 | ±0.10 | pass (vacuous) |
| cpt k6, capped demos | 0.004 | 0.010 | 0.000 | — | — |
| cpt k6, zero demos | 0.002 | 0.014 | 0.010 | — | — |
| cpt in-distribution | **0.958** | **0.998** | **0.998** | ≥0.80 | **pass** |
| retention | **0.998** | **0.998** | **1.000** | ≥0.80 | **pass** |

Gate summary: **learned the task** pass, **retention** pass, **no bare shortcut** pass,
**outside prior** pass (base 0.000), **selection** not testable (everything at floor),
**growth** fail on all three seeds.

---

## 4. Diagnostics on the held-out test

`test_k6`, 500 queries, `scripts/diagnose_h4.py`:

| Checkpoint | exact | format valid | p0 | p1 | p2 | p3 |
|---|---|---|---|---|---|---|
| base | 0.000 | 0.492 | 0.396 | 0.040 | 0.090 | 0.060 |
| s1337 | 0.000 | 0.394 | 0.732 | 0.100 | 0.096 | 0.202 |
| s2024 | 0.010 | 0.446 | 0.708 | 0.072 | 0.068 | 0.530 |
| s7 | 0.000 | 0.322 | 0.750 | 0.014 | 0.006 | 0.436 |

The leading digit is learned; the digit columns are at chance. Format validity collapses
from 0.96–1.00 in-distribution to 0.32–0.45 on the 3-carry test: the model emits
out-of-base digits (e.g. `12E5` in base 10) and truncated answers (`'1'`, `'14'`).

The demo-content controls are all at the same floor:

| Demo content | s1337 | s2024 | s7 |
|---|---|---|---|
| correct | 0.000 | 0.010 | 0.000 |
| wrong answers | 0.000 | 0.010 | 0.000 |
| capped (≤1 carry) | 0.004 | 0.010 | 0.000 |
| zeros | 0.002 | 0.014 | 0.010 |

Correct, wrong, capped, and zero demos are indistinguishable. The model is not selecting
a composition from the demos; it is failing before selection can happen.

---

## 5. What this means

The pre-registered `no_growth` branch fired: **cpt_k6 < 0.50 with cpt_indist ≥ 0.80** —
"the composition did not transfer; the prior expansion was too narrow."

This is consistent with the corrected T4: observation **selects** a composition the prior
already contains. H4 sharpens the boundary: the prior must contain the composition **at
the operation's carry depth**, not merely the operation. CPT added 3-operand addition at
≤1 carry. The demos could not extend it to 3 carries.

**What survives:**

- Offline CPT can add a new operation without destroying the old one. In-distribution
  0.958–0.998 and retention 0.998–1.000 are a real positive for the first half of the
  growth loop.
- The selection half is now bounded negatively: demos cannot supply a missing carry
  composition. This is the same boundary Arm C v1 found for a held-out base.
- The 44M S3 baseline, the OBSERVE-1 selection result, and the STRUCTURE-1 digit result
  are unaffected.

**What does not survive:**

- The H4 hypothesis that ≤1-carry CPT suffices for 3-carry selection.
- The original CPT budget (lr 1e-4). The amendment is recorded; the test was not read
  before it.

**What this is not:** evidence that the model memorized. In-distribution exact is
0.958–0.998 and retention is ~1.00; the failure is specific to the held-out composition.

---

## 6. Next (new pre-registration required)

The natural follow-up is a **graded-depth curriculum**: CPT on 1-carry **and 2-carry**,
test on 3-carry. If the model extrapolates one more carry, the prior expansion is
compositional in depth; if not, the prior must include the exact depth. A second variant
is to expose 3-carry **demos** during CPT while keeping queries at ≤1 carry, separating
"the model never saw the carry pattern" from "the model cannot propagate it."

Neither is a re-read of this test. Both need a new pre-registration before data generation.

---

## 7. Reproduce

```powershell
cd X:\Ai\df_lite

# data (already generated; audit PASS)
python data/gen_h4.py --out_dir data/h4_xfer `
  --n_train 100000 --n_val 5000 --n_test 2000 --seed 1337

# CPT (frozen budget; seed 1337 is the pilot checkpoint)
python train/cpt_h4.py `
  --ckpt kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
  --h4 data/h4_xfer --replay data/observe1_xfer `
  --steps 3000 --batch_size 128 --lr 5e-4 --replay_frac 0.75 `
  --seed 1337 --out runs/h4_cpt_s1337

# evaluation
python eval/h4_eval.py `
  --ckpts s1337=runs/h4_cpt_s1337/ckpt.pt `
          s2024=runs/h4_cpt_s2024/ckpt.pt `
          s7=runs/h4_cpt_s7/ckpt.pt `
  --data data/h4_xfer --observe1 data/observe1_xfer `
  --limit 500 --out runs/h4_results.json

# held-out diagnostics
python scripts/diagnose_h4.py --ckpt runs/h4_cpt_s7/ckpt.pt `
  --name s7_test_k6 --jsonl data/h4_xfer/test_k6/test.jsonl --limit 500
```
