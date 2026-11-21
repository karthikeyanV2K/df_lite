# H5 — Result: one-step depth extrapolation is real, but did not replicate at the gate

**Date:** 2026-11-14
**Pre-registration:** `H5_PREREG.json` (one amendment — 3,000 → 5,000 steps — recorded before the held-out test was read)
**Verdict in one line:** CPT at ≤2 carries put the 3-carry composition within reach —
k=6 hit **0.800 / 0.634 / 0.498** (H4: 0.000–0.010) with a demo dose-response on every
seed — but the registered growth gate (≥0.80) replicated on only **1 of 3** seeds, so
the pre-registered replication rule **failed**.

---

## 1. What was tested

Target: `AAA+BBB+CCC=DDDD` in base B.

| | Registered |
|---|---|
| CPT distribution | bases 3–16, at most **2 carry positions**, 100k rows |
| Test distribution | base 10, **all three columns carry**, k = 0…6 demos, **fresh seed 7331 rows** |
| Weights at test | frozen; no updates |
| Base control | the pre-CPT checkpoint on the same test |

The hypothesis: H4 showed the prior must contain the operation **at the composition's
carry depth**. H5 asks whether *one carry below* is enough — whether a depth-2 prior
can be selected and stretched to a depth-3 query by demos.

---

## 2. The budget amendment

The 3,000-step pilot (H4's frozen budget) reached in-distribution **0.740** — below the
0.80 gate — with retention **0.996**. The curve was still rising, so the budget was
extended to **5,000 steps**: in-distribution **0.855**, retention **0.992**. The
amendment is recorded in `H5_PREREG.json` and the 3-carry test was not evaluated at
either budget. The test was read once, after all three seeds were trained.

---

## 3. Results

500 queries per condition, three seeds.

### Base control (pre-CPT)

| Condition | s1337 | s2024 | s7 |
|---|---|---|---|
| k6 (3-carry, 6 demos) | **0.000** | **0.000** | **0.000** |
| in-distribution (≤2 carry) | 0.000 | 0.004 | 0.002 |
| retention (2-operand, 3-carry) | 0.958 | 0.954 | 1.000 |

### Registered gates

| Gate | s1337 | s2024 | s7 | Registered | Outcome |
|---|---|---|---|---|---|
| **cpt_k6 (growth)** | 0.498 | **0.800** | 0.634 | ≥0.80 on ≥2/3 seeds | **FAIL (1/3)** |
| cpt_k0 | 0.000 | 0.000 | 0.002 | ≤0.20 | pass 3/3 |
| base_k6 | 0.000 | 0.000 | 0.000 | ≤0.20 | pass 3/3 |
| cpt_k6 − base_k6 | +0.498 | +0.800 | +0.634 | ≥0.60 | pass 2/3 |
| \|wrong − correct\| | 0.004 | 0.002 | 0.006 | ≤0.10 | pass 3/3 |
| in-distribution | 0.940 | 0.992 | 0.980 | ≥0.80 | pass 3/3 |
| retention | 0.992 | 0.996 | 1.000 | ≥0.80 | pass 3/3 |

**Registered verdict: the replication rule failed.** The growth gate holds on s2024
only — and exactly at the threshold: n=500 gives a 95% CI of **[0.765, 0.835]**, so
0.800 is a boundary pass. s1337's CI is [0.454, 0.542], s7's is [0.592, 0.676]; both
are clearly below the gate.

**Post-hoc correction (2026-11-15).** A common-row re-score on a shared 500-row probe
set (seed 987654; now burned for confirmation) gives s2024 **0.776**, s1337 **0.502**,
s7 **0.580** — the boundary pass is a tie, the growth gate is **0/3** on common rows,
and 0.498 vs the 0.50 falsification line is one row. Treat the s2024 pass as
inconclusive. The pre-registered common-row re-score on fresh rows is Phase 0, P0.2.

The pre-registered falsification branch `depth_did_not_extrapolate` (cpt_k6 < 0.50 with
in-distribution ≥0.80) also does not cleanly fire: s1337 sits at 0.498, within noise of
the 0.50 line, and the branch's intent — an H4-style floor — describes none of the seeds.

### The k-curve (secondary evidence)

| k | s1337 | s2024 | s7 | mean |
|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.002 | 0.001 |
| 1 | 0.156 | 0.348 | 0.202 | 0.235 |
| 2 | 0.346 | 0.620 | 0.416 | 0.461 |
| 3 | 0.370 | 0.736 | 0.502 | 0.536 |
| 4 | 0.454 | 0.788 | 0.604 | 0.615 |
| 5 | 0.436 | 0.816 | 0.596 | 0.616 |
| **6** | **0.498** | **0.800** | **0.634** | **0.644** |

The curve rises with the number of demos on **every seed** and saturates near k=4–6.
H4's curve was flat at the floor at every k. This is the qualitative difference
between the two experiments: in H5 the demos are doing graded work.

### Demo-content controls

| Demo content | s1337 | s2024 | s7 |
|---|---|---|---|
| correct (3-carry) | 0.498 | 0.800 | 0.634 |
| wrong answers | 0.494 | 0.798 | 0.628 |
| capped (≤2 carry) | **0.518** | **0.814** | **0.642** |
| zeros | 0.058 | 0.144 | 0.076 |

Three facts, all pre-registered controls:

1. **Wrong answers ≈ correct** (Δ ≤ 0.006). The demos are not teaching.
2. **Capped demos ≈ full demos** (Δ ≤ 0.020). The demos do **not** need to demonstrate
   depth 3. The model is stretching a depth ≤2 circuit onto the depth-3 query —
   extrapolation, not copying.
3. **Zeros collapse** to 0.06–0.14. Valid demo scaffolding is required; k=0 is 0.000.
   The effect is demo-dependent but demo-content-insensitive: the prompt must look like
   the task, and the answers in it do not matter.

---

## 4. Diagnostics on the held-out test

`test_k6`, 500 queries, `scripts/diagnose_h4.py` (p0 = leading digit, p3 = units):

| Checkpoint | exact | format valid | p0 | p1 | p2 | p3 |
|---|---|---|---|---|---|---|
| s1337 | 0.498 | 0.908 | 0.946 | 0.812 | **0.554** | 0.906 |
| s2024 | 0.800 | 0.920 | 0.956 | **0.824** | 0.898 | 0.990 |
| s7 | 0.634 | 0.838 | 0.910 | **0.714** | 0.764 | 0.938 |

Format validity is **0.84–0.92**, versus **0.32–0.45** in H4. The failures are
arithmetic, not malformed output. The two middle columns (p1 hundreds, p2 tens) are the
weakest on every seed; the endpoints (p0 carry-out, p3 units) are at 0.91–0.99. The
middle columns are exactly the ones that must **receive and emit** a carry.

The concrete errors confirm it:

- `054+740+218=1012 → 1002` (s1337) — tens carry dropped
- `390+911+629=1930 → 1920` (s1337) — tens carry dropped
- `778+900+536=2214 → 2204` (s2024) — tens carry dropped
- `829+315+864=2008 → 19A8` (s1337, s2024) — full chain break, out-of-base digits

The dominant failure mode is a **leaky middle carry**: the depth-2 carry circuit
holds the chain for one column but drops it under an incoming carry, or occasionally
emits an out-of-base digit. The composition is represented; the chain is noisy.

---

## 5. What this means

The registered outcome is a **failure of the growth gate's replication rule**, and that
is what the record should say. But the experiment also produced a clean qualitative
result that neither the pass nor the no-growth branch anticipated, and it revises the
H4 boundary:

- **H4 (depth-1 prior):** k=6 was **0.000–0.010**. Demos did nothing at any k.
- **H5 (depth-2 prior):** k=6 is **0.498–0.800**, rising in k on every seed.

So the boundary is not "the prior must contain the exact carry depth." It is:
**the prior must be within one carry of the target, and one step of extrapolation is
real but seed-dependent.** Depth distance 2 → floor (H4). Depth distance 1 → 0.50–0.80
(H5). What is missing is the depth-distance-0 point: CPT at 3 carries, test at 3 carries.

**What survives:**

- The growth loop's first half again: in-distribution 0.940–0.992 with retention
  0.992–1.000 at a deeper CPT target, at 5,000 steps.
- A demo dose-response on a composition the CPT distribution never showed at depth 3 —
  with wrong-answer and capped-demo controls intact, this is the cleanest evidence so
  far that observation *selects and stretches* a nearby prior composition rather than
  copying demo content.
- The k=0 floor (0.000–0.002) and zeros collapse: no bare shortcut.

**What does not survive:**

- The 0.80 growth gate as a *reliable* property of the depth-2 curriculum. It held on
  1/3 seeds; a boundary pass at that.
- Any claim that one-step depth extrapolation is robust at 3.2M params. Seed variance
  (0.50 vs 0.80) is larger than the gap to the gate.

**What this is not:** an H4 repeat. The effect moved from 0.000–0.010 to 0.498–0.800
across three seeds; "no growth" would be a misreading of this table.

---

## 6. Next (new pre-registration required)

The ladder has two rungs and needs its third:

- **H6 — exact-depth positive control:** CPT at 3 carries, test at 3 carries (fresh
  test seed). H5's in-distribution arms are already exact-depth controls for depths 1
  and 2 (0.958–0.998 and 0.940–0.992). If H6 lands ≥0.95, the depth-distance law is
  clean: exact ≈ 1.0, one-below ≈ 0.64, two-below ≈ 0.00 — and the H5 shortfall is
  attributable to extrapolation strength, not task difficulty.
- **Seed-variance study:** 5 fresh seeds on the depth-2 curriculum to estimate the k=6
  distribution. Answers whether s2024 is the outlier or s1337 is.

Neither is a re-read of this test. Both need a new pre-registration before data
generation or training.

---

## 7. Reproduce

```powershell
cd X:\Ai\df_lite

# data (already generated; audit PASS; fresh test seed 7331)
python data/gen_h4.py --out_dir data/h4b_xfer `
  --max_carries_train 2 --max_carries_indist 2 `
  --n_train 100000 --n_val 5000 --n_test 2000 --seed 7331

# CPT (frozen budget; seed 1337 is the 5k pilot checkpoint)
python train/cpt_h4.py `
  --ckpt kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
  --h4 data/h4b_xfer --replay data/observe1_xfer `
  --steps 5000 --batch_size 128 --lr 5e-4 --replay_frac 0.75 `
  --seed 1337 --out runs/h5_cpt_s1337

# base control
python eval/h4_eval.py --ckpts base1337=kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
  --data data/h4b_xfer --observe1 data/observe1_xfer --limit 500 --demo_cap 2 `
  --out runs/h5_base.json

# held-out test (read once, after all seeds trained)
python eval/h4_eval.py `
  --ckpts s1337=runs/h5_cpt_s1337/ckpt.pt `
          s2024=runs/h5_cpt_s2024/ckpt.pt `
          s7=runs/h5_cpt_s7/ckpt.pt `
  --data data/h4b_xfer --observe1 data/observe1_xfer `
  --limit 500 --demo_cap 2 --out runs/h5_results.json

# held-out diagnostics
python scripts/diagnose_h4.py --ckpt runs/h5_cpt_s2024/ckpt.pt `
  --name h5_s2024_test_k6 --jsonl data/h4b_xfer/test_k6/test.jsonl --limit 500
```
