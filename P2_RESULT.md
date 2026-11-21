# P2_RESULT.md — Phase 2: does capacity raise the d1 rung?

**Executed:** 2026-11-17 → 2026-11-18 · **Registration:** `P2_PREREG.json`
(amendments A1–A4, all written before their respective reads) · **Cost:** ~3.2 h
of the 30 h weekly Kaggle quota, $0 · **Devices:** every GPU hour on Kaggle
T4s; the laptop trained nothing after amendment A4.

---

## 0. Verdict summary

| # | Registered prediction | Registered criterion | Result | Verdict |
|---|---|---|---|---|
| P1 | **P1_capacity_d1** | d1(k=6) ≥ 0.80 on ≥ 2 of 3 valid bases | **0.000 / 0.002 / 0.000** | **FAIL** |
| P2 | P2_d0_ceiling | d0(k=6) ≥ 0.90 on ≥ 2 of 3 valid bases | 0.948 / 0.966 / 0.984 | **PASS** |
| P3 | P3_ordering | d2 < d1 < d0 on ≥ 2 of 3 valid bases | d1 ≈ d2 ≈ 0 on all 3 | **FAIL** |
| P4 | P4_controls | \|wrong−k6\| ≤ 0.10, \|capped−k6\| ≤ 0.10, zeros ≤ 0.30 | max dev 0.002; zeros ≤ 0.14 | **PASS** |
| P5 | P5_retention | retention ≥ 0.95 on ≥ 2 arms per curriculum | h4 2/3, h6 3/3 | **PASS** |

All eight manipulation checks (M0–M5 + M0b) **PASS**; the read is 9
checkpoints × 11 cells × 500 rows, complete, one-shot.

**Headline: at 12.4M parameters the middle rung did not rise — it is at the
floor.** 3.85× the parameters and 1.88× the tokens of the 3.2M base bought
**nothing** on the never-shown composition (d1 = 0.000 [0.000, 0.0076] on two
of three seeds). The d1 rung is **coverage-bound, not capacity-bound**, within
this design's power. Per amendment A1, a 44M arm is **not earned** by this
result.

---

## 1. What was registered and asked

`P2_PREREG.json`: *"At 12.4M parameters, with the same OBSERVE-1 prior and the
same CPT curricula, does the distance-1 rung rise from 0.620 toward the d0
rung? I.e. is the middle rung capacity-bound or coverage-bound?"*

Design: 3 base seeds (31415, 27182, 16180) × a 12.4M base (7L/6H/384d,
12,399,360 params, 15,000 steps) → base competence screen (M0, OBSERVE-1 k=8 ≥
0.92) → two CPT arms per seed (5,000 steps, 75% replay):
**d1** = `data/h4_xfer` (≤1-carry; the 3-carry composition never shown), **d0**
= `data/h6_xfer` (natural, up to 3 carries). One-shot read on the frozen
`data/p2_common` set (seed 20261202, hash-pinned): cells k0–k6,
k6_wrong/k6_capped/k6_zeros (control re-render seed 500), indist, retention;
500 scored rows per cell; per-row 0/1 vectors for paired tests.

The registered ladder reference from P0.2/P0.3 at 3.2M: **d2 = 0.005, d1 =
0.620, d0 = 0.967**.

## 2. Execution record

**Device history (amendments A3 → A4).** Originally seed 31415 was assigned to
the laptop and the other two seeds to Kaggle (A3, per-seed device consistency).
After the laptop's h6 arm was OOM-killed by host memory pressure (VALORANT
holding ~5 GB RAM) and the user instructed that no GPU work run on the laptop,
amendment A4 moved the phase entirely to Kaggle: seed 31415's base **retrained
from scratch** on a T4 with the registered recipe/seed, its two arms trained
there, and the read moved to one T4. The laptop-trained base and h4 arm are
**superseded**: they were never read and enter no criterion.

**Kernel chain (all on `karthikeyanv2k`, one account):**

| kernel | role | outcome |
|---|---|---|
| `p2-bases-seeds-27182-and-16180` | 2 bases + screens + gate | COMPLETE, 0.86 h |
| `p2-arms` v2 | 4 arms for seeds 27182/16180 | COMPLETE, ~0.7 h |
| `p2-seed-31415` | retrained seed 31415: base + gate + 2 arms | training COMPLETE (gate PASS 3/3, base k8 = 1.000); kernel marked ERROR by a display-cell `NameError` **after** all artefacts were written |
| `p2-read` v1 | read attempt | aborted **before scoring anything** — its input list was rejected at push time; nothing scored |
| `p2-read` v2 | read attempt | aborted **before scoring anything** — the read-set manifest mixed provenance keys into the hash map; nothing scored |
| `p2-read` v3 | **the one-shot read** | COMPLETE, 325 s of scoring; the post-read summary cell crashed on a display bug (`'int' has no .get'`, it hit the `*.rows.json` files) **after** all 18 result files were written |

**Provenance is hash-pinned end to end.** All 9 checkpoints carry sha256 in
`karthikeyanv2k/p2-seed31415-ckpts` (manifest: hash + step + producing kernel);
the read kernel verified every hash before scoring, and the local staging
(`scripts/stage_p2_read_results.py`) re-verified all 9 against the same
manifest. The read set `data/p2_common` was frozen as
`karthikeyanv2k/p2-common-readset` with per-file sha256 and verified the same
way. The scored bytes are provably the registered bytes.

**Two of the three aborted attempts are recorded in amendment A4** (written
before the successful read). No cell was scored twice; the one-shot guarantee
holds — v3 is the first kernel that got past verification.

**Screens on the read device (the homogeneous covariate, A3/A4):** k8 =
1.000 (s31415), 0.922 (s27182), 1.000 (s16180) — identical to the values
measured on the training kernels and, earlier, on the laptop. 3/3 valid → the
gate was PASS before any arm trained (stopping rule honoured: kernel A decided
the gate; kernel B read it and only then trained arms).

**Quota note (A4, corrected by A5):** A4 originally claimed that all four local
access-token files were sessions of one account. **That was wrong** — see
amendment A5 and `KAGGLE_ACCOUNTS.md`. A controlled re-test (explicit
`KAGGLE_API_TOKEN` per probe, bogus-token negative control) shows **four
separate accounts**: `karthikeyanv2k` (the one that ran all of Phase 2: 2.79 h
used / 27.21 h left), `family-acc1` (0 / 30 h), `family-acc3` (0 /
30 h), `family-acc4` (0 / 30 h). The earlier "one account" reading came
from an invalid isolation method: CLI 2.2.5 ignores `KAGGLE_CONFIG_DIR` for
token auth. All Phase-2 kernels and artefacts were produced on
`karthikeyanv2k`; the other three accounts were never used, and no Phase-2
number or verdict depends on this note.

## 3. Manipulation checks (all PASS)

| check | result |
|---|---|
| M0 base competence (k8 ≥ 0.92) | PASS — 1.000 / 0.922 / 1.000 (s27182 is 2 rows above the bar; see §8) |
| M0b ≥ 2 valid bases | PASS — 3/3 |
| M1 outside the prior (base k6 = 0) | PASS — 0.000 on all 3 bases |
| M2 arms trained to 5,000 with metrics | PASS — 6/6 |
| M3 read-set freshness (audits, zero overlap) | PASS — generator audit `PASS: true`, query/demo overlap 0 |
| M4 headroom | PASS — max prompt 114 chars, block 128 |
| M5 read complete (9 × 11 cells) | PASS — 18 result files |
| (retention gate M6-analogue) | see P5: 5 of 6 arms ≥ 0.95; one arm at 0.910, reported per-arm |

## 4. The read (exact, 500 rows/cell, greedy)

```
checkpoint                k0     k1     k2     k3     k4     k5     k6  k6_wrong k6_capped k6_zeros indist reten
----------------------------------------------------------------------------------------------------------------------
base_s31415            0.000  0.000  0.000  0.000  0.000  0.000  0.000    0.000    0.000    0.000 0.000 1.000
p2_h4_cpt_s31415       0.000  0.000  0.000  0.000  0.000  0.000  0.000    0.000    0.000    0.022 0.000 1.000
p2_h6_cpt_s31415       0.002  0.726  0.918  0.932  0.942  0.966  0.948    0.948    0.956    0.140 0.972 1.000

base_s27182            0.000  0.000  0.000  0.000  0.000  0.000  0.000    0.000    0.000    0.000 0.000 0.922
p2_h4_cpt_s27182       0.000  0.002  0.000  0.000  0.000  0.002  0.002    0.002    0.002    0.008 0.000 0.910
p2_h6_cpt_s27182       0.000  0.666  0.898  0.936  0.958  0.968  0.966    0.964    0.966    0.064 0.964 0.960

base_s16180            0.000  0.000  0.000  0.000  0.000  0.000  0.000    0.000    0.000    0.000 0.000 1.000
p2_h4_cpt_s16180       0.000  0.004  0.000  0.002  0.000  0.000  0.000    0.000    0.002    0.018 0.002 1.000
p2_h6_cpt_s16180       0.000  0.782  0.928  0.960  0.972  0.988  0.984    0.986    0.976    0.102 0.982 1.000
```

Key k6 CIs (Wilson, 500 rows): d1 arms 0.0000 [0.0000, 0.0076] (s31415,
s16180), 0.0020 [0.0004, 0.0112] (s27182); d0 arms 0.9480 [0.9249, 0.9643],
0.9660 [0.9462, 0.9787], 0.9840 [0.9687, 0.9919].

The h4 arms' in-training validation (`h4_val_exact`, ≤1-carry, their own
distribution): **0.94 / 0.97 / 0.88** — the curriculum was learned; it simply
did not transfer.

**The `indist` cell, stated precisely:** per the generator's own note
(`data/gen_p02_common.py`), `test_indist` is *a second k=6-condition draw from
an independent RNG stream* (written because `eval/p03_eval.py` loads it
unconditionally) — **not** a ≤1-carry in-distribution probe, despite the name.
No registered prediction uses it. The h4 arms' 0.000 there matches their 0.000
on k6, as it must.

## 5. The registered predictions

### P1_capacity_d1 — **FAIL** (the headline)

d1(k=6) = 0.000 / 0.002 / 0.000, family mean 0.0007 (sd 0.0012), against a
registered bar of 0.80. The upper CI bound on the two zero seeds is 0.0076:
**if any transfer exists at 12.4M it is below 0.8 %, not near 62 %**. The
capacity hypothesis is rejected within this design's power: 3.85× parameters
and 1.88× tokens did not move the rung at all, let alone toward 0.80.

Per A1: (a) this FAIL cannot be worded as "capacity alone" anything — the arm
also had fewer tokens/parameter (19.82 vs 40.66) — but (b) a FAIL is the
conservative direction: **more of both scale inputs bought less than nothing**,
so the d1 rung is not a simple training-budget limit at this scale either.
(c) The 44M arm is **not earned**; if it is ever run it first needs a
token-matched 12M control (~30,771 steps at 40.66 tok/param).

### P2_d0_ceiling — **PASS**

d0(k=6) = 0.948 / 0.966 / 0.984, family mean 0.966 (sd 0.018). The ceiling
replicates at 12.4M essentially at the 3.2M value (0.967). The base recipe
scales to the ceiling without loss.

### P3_ordering — **FAIL** (the ladder collapsed to two rungs)

Registered: d2 < d1 < d0 on ≥ 2 of 3 valid bases. Observed: d2 = 0.000,
d1 = 0.000/0.002/0.000 → **d1 ≯ d2** anywhere. The McNemar test on the same
rows gives d1 vs d2 p = 1.000 (0–1 discordant pairs) — the d1 arm is
statistically **indistinguishable from its base** on the held-out composition,
while d0 vs d1 is p ≤ 1.6e−145 (474–492 discordant pairs, all one direction).
At 12.4M the ladder is binary: a composition either appears in the curriculum
(d0 → ~0.97) or it does not (d1 → ~0). The 3.2M middle rung (0.620) did not
survive scaling — see §8.

### P4_controls — **PASS**

For both curricula on all three seeds: |wrong − k6| ≤ 0.002, |capped − k6| ≤
0.002, zeros ≤ 0.140. Reading: the d0 arm's competence does **not** depend on
the demo *answers* being correct (wrong-answer demos score 0.948–0.986), but
it does depend on the demo *operands* (all-zero demos collapse to
0.064–0.140). The demos are used as a structural template the computation runs
on — not as answers to copy, and not as an answer-content signal. This is the
opposite of the 3.2M picture at P0.5, where demo answer content carried
condition-specific signal.

### P5_retention — **PASS** (one arm below the bar, reported)

Retention ≥ 0.95 on ≥ 2 arms per curriculum: h4 2/3 (1.000, **0.910**, 1.000),
h6 3/3 (1.000, 0.960, 1.000). Seed 27182's h4 arm dropped to 0.910 — the one
soft spot in the phase; it is the same seed whose base sat 2 rows above the
M0 bar. By the registered criterion P5 PASSes; the per-arm values are recorded
so nobody has to trust the summary.

## 6. Paired McNemar exact (same rows, one-shot vectors)

| seed | comparison | b01 | b10 | p |
|---|---|---|---|---|
| 31415 | d1 vs d2 | 0 | 0 | 1.000 |
| 31415 | d0 vs d1 | 474 | 0 | 4.1e−143 |
| 31415 | d0 vs d2 | 474 | 0 | 4.1e−143 |
| 27182 | d1 vs d2 | 1 | 0 | 1.000 |
| 27182 | d0 vs d1 | 482 | 0 | 1.6e−145 |
| 27182 | d0 vs d2 | 483 | 0 | 8.0e−146 |
| 16180 | d1 vs d2 | 0 | 0 | 1.000 |
| 16180 | d0 vs d1 | 492 | 0 | 1.6e−148 |
| 16180 | d0 vs d2 | 492 | 0 | 1.6e−148 |

## 7. Family statistics (valid bases only; per-seed values above are primary)

| quantity | mean | sd | n |
|---|---|---|---|
| d2 (base k6) | 0.0000 | 0.0000 | 3 |
| d1 (h4 k6) | 0.0007 | 0.0012 | 3 |
| d0 (h6 k6) | 0.9660 | 0.0180 | 3 |
| base k8 | 0.9740 | 0.0450 | 3 |

Covariate correlation (base k8 vs d1 k6) computes to −1.0 on n = 3 — **not
interpretable**: d1 is ~0 everywhere, so the correlation is an artifact of a
constant outcome. Reported, not used.

## 8. Interpretation — and the one thing that needs care

**The registered conclusion.** At 12.4M, with the curriculum held fixed, the
never-shown composition is not acquired: the d1 arm learns its own distribution
to 0.88–0.97 and transfers **nothing** (≤ 0.8 % upper bound on two seeds) to
the 3-carry composition. The middle rung is coverage-bound at this scale.
Scaling the model 3.85× while scaling tokens 1.88× did not purchase rule-level
composition — it purchased the ceiling on what was shown (d0 ≈ 0.97) and
nothing else. That is the phase's clean, registered answer.

**The descriptive surprise, handled with the care it deserves.** At 3.2M the
same-shaped curriculum produced d1 = 0.620; at 12.4M it produces ≈ 0.000.
This is **not** a registered cross-scale comparison and must not be read as
"more capacity destroys transfer": the two scales differ in base recipe (4L/
4H/256d × 8,000 steps vs 7L/6H/384d × 15,000 steps), block size (32→128),
and CPT dose (2,000 steps @ 50 % replay vs 5,000 @ 75 %). What *is* safe to
say: the 3.2M middle rung was not a robust property of the curriculum — it did
not survive a recipe change — so any "the model composes" claim built on it
was already fragile. A clean cross-scale claim needs the token-matched control
A1(c) already demands.

**s27182 is the weak seed and it is coherent.** Its base cleared M0 by 2 rows
(0.922), its h4 retention dipped to 0.910, and its d0 ceiling (0.966) sits
between the other two. Nothing in the registered conclusions changes if that
seed were the only one — the criteria were written for ≥ 2 of 3 precisely so
one weak seed cannot flip a verdict, and none did.

**What P4 changes about the mechanism story.** At 3.2M (P0.5) demo *answer
content* carried measurable condition-specific signal. At 12.4M the d0 arm is
answer-content-blind (wrong-answer demos score 0.95+) but operand-dependent
(zeroed demos collapse). The in-context channel that matters at this scale is
the operand structure, not the answers. Any later claim of "learning from
demonstrations" at 12M+ must be tested against the wrong-answer control, which
this phase passes trivially.

## 9. Consequences

1. **P1 FAIL ⇒ the d1 rung is coverage-bound at 12.4M** — the registered
   kill-line for "just add capacity".
2. **The 44M Phase-2 arm is not earned** (A1c). Phase 3 (44M, natural
   language) is a *different* question on a *different* substrate and proceeds
   on its own registration — but nothing in Phase 3 may cite P2 as evidence
   that scale buys composition; it cannot.
3. **The offline-loop recipe is validated at 12.4M** (P2, P4, P5 PASS): the
   replay mix holds the prior (retention ≥ 0.91 everywhere, ≥ 0.95 on 5/6
   arms), the controls are inert, and the ceiling replicates.
4. **Methodology wins worth keeping:** the hash-pinned read (checkpoints +
   rows), the one-shot discipline that survived three aborted kernel attempts,
   per-row vectors enabling exact McNemar, and verdict logic proven against a
   7-scenario selftest before the read landed.

## 10. Amendments applied (all pre-read)

| id | when | what |
|---|---|---|
| A1 | before any P2 training | token/param caveat (19.82 vs 40.66 tok/param); "capacity alone" wording banned; FAIL is conservative; 44M arm needs a token-matched 12M control |
| A2 | before any P2 read | read-set rejection sampling; generator writes nothing unless audits pass; runner requires `audit.PASS` |
| A3 | before any P2 arm | per-seed device consistency; laptop screens recomputed for a homogeneous covariate; two-kernel stopping-rule compliance |
| A4 | before the read, after the laptop h6 arm died | full move to Kaggle; laptop artefacts superseded; seed 31415 retrained; read on one T4; read set + all 9 checkpoints hash-pinned as datasets; quota note (**superseded — the "4 tokens = 1 account" claim was false**) |
| A5 | after the read (quota-audit follow-up) | **factual correction only**: the four token strings are four separate accounts (`karthikeyanv2k`, `family-acc1`, `family-acc3`, `family-acc4`); all Phase-2 work ran on `karthikeyanv2k`; no criterion, row, seed, dose or verdict changes |

## 11. Reproduction

- Read outputs: `runs/p2_eval/*.json` + `*.rows.json` (per-cell accuracies and
  the per-row 0/1 vectors), staged from kernel `p2-read` v3 by
  `scripts/stage_p2_read_results.py` (hash re-verified).
- Analysis: `python scripts/p2_analyze.py` → `runs/p2_analysis.json`;
  selftest `scripts/_selftest_p2_analyze.py` (7 scenarios, ALL CHECKS PASSED).
- Tables: `python scripts/p2_tables.py`; CIs: `python scripts/p2_cis.py`.
- Kernel logs: `kaggle/out_p2_read_v3/p2-read.log` (the read, with the
  per-checkpoint hash verifications), `kaggle/out_p2_seed31415/p2-seed-31415.log`
  (the retrain + gate).
- Checkpoint manifest: `kaggle/push_p2_ckpts/manifest.json`; read-set manifest:
  `kaggle/push_p2_common/manifest.json`.
