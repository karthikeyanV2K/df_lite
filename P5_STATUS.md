# P5 induction read — CLOSED

Closed: 2026-11-20. Verdicts: **`P5_RESULT.md`** (regenerate with
`python scripts/p5_analyze.py --dir runs/p5 --out P5_RESULT.md`).

## What P5 was

The first white-box read of the project, and the first experiment that cost
**zero GPU-hours**. It asked whether the induction circuit — the
previous-token → induction-head pair that lets a transformer copy a sequence it
has only seen once — exists in the P4 craft checkpoint, whether it is causal,
and whether 126M has more of it than the 43.7M base at the identical token
budget (1,474,560,000 tokens).

Read code: `eval/p5_induction.py` (manual attention recomputation, head metrics,
behaviour, top-3 ablation, placebo ablation, random-init control). Thresholds
and the exposure disclosure: `P5_PREREG.json`. The read ran on the laptop CPU
in float32 and reproduced P4's harmonized losses to ~6e-8, so it is on the same
scale as the registered numbers.

## Verdicts (C1–C6, all six registered predictions passed)

| id | prediction | measured | verdict |
|---|---|---|---|
| C1 | craft copies a repeated random sequence: acc1 ≥ 0.50, gain ≥ 4.0 nats | acc1 **0.6551** [0.6447, 0.6654], gain **+9.50** ± 0.05 nats | PASS |
| C2 | craft copies a repeated natural-text sequence: acc1 ≥ 0.50 | acc1 **0.8699** [0.8624, 0.8771] | PASS |
| C3 | zeroing the top-3 induction heads removes ≥ 40% of the gain and raises English val loss ≤ 20% | gain **−71.1%**, val **+2.6%** | PASS |
| C4 | 126M gain > 44M gain, paired bootstrap 95% CI > 0 | +9.50 vs +9.38, diff **+0.12** [+0.05, +0.19] | PASS |
| C5 | random-init control scores ~0 | acc1 0.0000 / 0.0001, max head excess 0.000 | PASS |
| C6 | placebo-3 drop ≤ 50% of the top-3 drop | 1.0% vs 71.1% (0.01x) | PASS |

C4 passes but is the least interesting line in the table. Both models sit near
the ceiling log(16384) = 9.70 nats, which compresses the gain metric; the
honest effect size is the 4.8-point accuracy gap (0.6551 vs 0.6068), not
+0.12 nats.

## The result that matters (a negative result)

**The induction circuit is already present and deployed at 43.7M parameters
and 1.47B tokens.** The base's best head (L9H0, excess 0.848) is *stronger*
than the craft model's best (L6H6, 0.826). At this token budget, scale from
44M to 126M does not buy the circuit — it buys **breadth**: 19 heads with
excess ≥ 0.10 in the craft model vs 5 in the base.

The exploratory addendum (A2, written before its data existed) sharpens it:
one dominant head plus weaker copies, in both models. Craft L6H6 alone removes
56.5% of the copying; base L9H0 alone removes 40.7%. The circuit is neither
fully serial nor fully redundant, and the dominant head is somewhat stronger
in the larger model — but it is not new.

## Measured facts

| quantity | craft 126M | base 43.7M | control 126M |
|---|---|---|---|
| params | 125,854,464 | 43,724,288 | 125,854,464 |
| random-family acc1 (2nd copy) | 0.6551 | 0.6068 | 0.0000 |
| random-family gain (nats) | +9.503 | +9.383 | −0.000 |
| natural-family acc1 | 0.8699 | 0.8378 | 0.0001 |
| best head by excess | L6H6 0.826 | L9H0 0.848 | — (0.000) |
| heads with excess ≥ 0.10 | 19 | 5 | 0 |
| top-3 ablation: gain | 9.503 → 2.745 (−71.1%) | 9.383 → 2.008 (−78.6%) | n/a |
| top-3 ablation: val loss | 3.2787 → 3.3643 (+2.6%) | 3.5340 → 3.6865 (+4.3%) | n/a |
| placebo-3 ablation: gain | 9.503 → 9.408 (−1.0%) | 9.383 → 9.244 (−1.5%) | n/a |

Reference val losses from P4: craft 3.2787, base 3.5340. The read's own manual
path gives 3.278685 / 3.533967, differences of 6e-8.

## Artefacts

| what | where |
|---|---|
| registered reads | `runs/p5/craft126m.json`, `base52m.json`, `ctrl126m.json` (+ `.log`) |
| exploratory single-head reads | `runs/p5/craft126m_single.json`, `base52m_single.json` |
| read code | `eval/p5_induction.py` (unchanged by A2) |
| exploratory code | `scripts/p5_single_head.py` |
| analyzer | `scripts/p5_analyze.py` |
| verdicts | `P5_RESULT.md` |
| prereg + amendments A1/A2 | `P5_PREREG.json` |
| checkpoints | `kaggle/out_p4_s3_v4/.../lm126m_craft/ckpt.pt`, `kaggle/out_lm44m_s2_probe/.../lm44m_s1/ckpt.pt` |

## Cost

**0 GPU-hours, $0, no Kaggle quota consumed.** The checkpoints, `val.bin` and
tokenizer were already local; all reads ran on the laptop CPU (float32, 8
threads). Total wall time **~15 min**: 11.0 min for the three registered reads
(craft 7.1, base 2.7, control 1.3) and 3.5 min for the six exploratory
single-head passes. Per-run times are in each JSON's `wall_s`.

Provenance note: `eval/p5_induction.py` gained two descriptive aggregates
(`acc1_first`, `logp_first`) between the first craft run and the base run. No
measured quantity changed, and the craft read was re-executed to completion
with the final file, reproducing every number exactly (acc1 0.6551, gain
+9.503, same heads, same ablation values) — the read's second complete run.
All three JSONs now come from one file, sha256 `f226d72380094e96…`, recorded in
`P5_RESULT.md`.

## What P5 establishes

1. The induction circuit in this model family is real, measurable with a
   manual attention path, and **causal**: zeroing three heads removes 71% of
   the copying while English val loss rises only 2.6%, and a placebo-3 ablation
   moves the gain by 1%.
2. The behaviour is not a measurement artefact: a random-init model of the same
   shape scores 0.0000 / 0.0001 on the same sequences.
3. It exists at 43.7M / 1.47B tokens, so it is not an emergence threshold
   crossed somewhere between 44M and 126M at this data budget.

## What P5 does not establish

- **Not a scaling curve.** One seed per model; the two checkpoints differ in
  depth and width together (11L/8H/512d vs 16L/12H/768d).
- **Not a composition proof.** The prev → induction link is inferred from layer
  order, `prev`/`ind` statistics and ablation. No activation patching.
- **Not a general in-context-learning claim.** Copying a repeat is one probe.
- **Gain is not comparable across families.** Natural-text gain (~3.1 nats) is
  lower because English is already predictable on the first copy; compare the
  accuracy columns.

## Prereg honesty note

Before `P5_PREREG.json` was filed, a 16-sequence timing smoke printed head-level
excess (max 0.819 at L6H6) and `prev` (max 0.945 at L4H0). That means
*existence* and *layer order* were exposed; D1–D3 are therefore descriptive, not
confirmatory. The six confirmatory predictions were all on quantities the smoke
never computed: behavioural copying on both families, ablation causality **and**
specificity, the paired 126M-vs-44M bootstrap, the random-init control and the
placebo. The prereg records exactly what the smoke printed and what it did not.

Amendment A1 corrects the base's parameter count (52,112,896 → 43,724,288; the
tied embedding was counted twice). Amendment A2 registers the single-head
ablation as **exploratory** and written before its data existed.

## Next options (not started)

1. **Fold P5 into `SYNTHESIS.md`** — the project now has a behavioural result
   (P4: 126M beats 44M by 0.255 nats) and a mechanistic negative result (P5:
   the circuit is not what scale bought). That contrast is the paper-shaped
   story.
2. **Activation patching** to test composition (prev head → induction head),
   which would upgrade "inferred" to "shown". Still CPU-only and cheap.
3. **CPT dose-response** or **350M** — unchanged from the P4 ranking; neither
   is justified by P5, and neither gets cheaper by waiting.
