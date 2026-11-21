# P5 induction read - verdicts

Read: `runs\p5`  |  sequences: 128 per family, L=64, seed 50505  |  device CPU float32, one code path

| id | prediction | measured | verdict |
|---|---|---|---|
| C1 | craft copies the random repeat: acc1 >= 0.5, gain >= 4.0 nats | acc1 **0.6551** [0.6447, 0.6654], gain **+9.50** +- 0.05 nats | PASS |
| C2 | craft copies the natural repeat: acc1 >= 0.5 | acc1 **0.8699** [0.8624, 0.8771] | PASS |
| C3 | top-3 ablation: gain -40% relative, val +20% relative | gain **-71.1%**, val **+2.6%** | PASS |
| C4 | 126M gain > 44M gain (registered label `base52m`), paired 95% CI > 0 | +9.50 vs +9.38, diff **+0.12** [+0.05, +0.19] | PASS |
| C5 | random init scores ~0 | acc1 0.0000 / 0.0001, max excess 0.000 | PASS |
| C6 | placebo-3 drop <= 50% of top-3 drop | drop 1.0% vs 71.1% (0.01x) | PASS |

## Head-level measurements (descriptive, D1-D3)

`excess = ind - ctrl` is attention to the exact induction target above its neighbourhood; `ind` alone can be inflated by a head that attends broadly. Uniform attention over 128 positions is 0.0078.

| model | best head (L,H) | excess | ind | prev | dup | heads with excess >= 0.10 |
|---|---|---|---|---|---|---|
| craft126m | L6H6 | 0.826 | 0.828 | 0.010 | 0.011 | 19 |
| base52m | L9H0 | 0.848 | 0.852 | 0.011 | 0.015 | 5 |
| ctrl126m | L3H1 | 0.000 | 0.011 | 0.035 | 0.011 | 0 |

D2 layer order: craft top-excess layer 6 vs top-prev layer 4; base 9 vs 8.

D3 anti-alignment: craft's best head has ind 0.828 vs dup 0.011 - targets the position AFTER the previous occurrence (induction).

The control's row names the argmax head only because the table needs a cell: its excess is 0.000 everywhere and its `ind` of 0.011 is close to the 0.0078 uniform baseline, which is what a model with no circuit should show.

### Top 10 heads by excess, random family

**craft126m**

| layer | head | excess | ind | prev | dup |
|---|---|---|---|---|---|
| 6 | 6 | 0.826 | 0.828 | 0.010 | 0.011 |
| 10 | 1 | 0.658 | 0.665 | 0.011 | 0.049 |
| 8 | 8 | 0.590 | 0.602 | 0.014 | 0.021 |
| 12 | 10 | 0.566 | 0.580 | 0.018 | 0.026 |
| 7 | 2 | 0.539 | 0.558 | 0.013 | 0.022 |
| 12 | 5 | 0.484 | 0.505 | 0.023 | 0.026 |
| 11 | 2 | 0.311 | 0.327 | 0.016 | 0.036 |
| 11 | 10 | 0.257 | 0.317 | 0.015 | 0.047 |
| 11 | 4 | 0.223 | 0.239 | 0.023 | 0.025 |
| 12 | 1 | 0.195 | 0.219 | 0.019 | 0.021 |

**base52m**

| layer | head | excess | ind | prev | dup |
|---|---|---|---|---|---|
| 9 | 0 | 0.848 | 0.852 | 0.011 | 0.015 |
| 9 | 6 | 0.502 | 0.522 | 0.017 | 0.030 |
| 10 | 1 | 0.480 | 0.496 | 0.018 | 0.018 |
| 10 | 2 | 0.248 | 0.265 | 0.019 | 0.028 |
| 8 | 4 | 0.139 | 0.164 | 0.022 | 0.043 |
| 10 | 0 | 0.083 | 0.102 | 0.037 | 0.017 |
| 10 | 4 | 0.071 | 0.087 | 0.029 | 0.013 |
| 10 | 3 | 0.060 | 0.077 | 0.026 | 0.021 |
| 10 | 5 | 0.026 | 0.039 | 0.034 | 0.016 |
| 9 | 2 | 0.024 | 0.044 | 0.027 | 0.020 |

### Family detail

| model | family | acc1 (2nd copy) | Wilson95 | gain (nats) |
|---|---|---|---|---|
| craft126m | random | 0.6551 | [0.6447, 0.6654] | +9.503 +- 0.046 |
| craft126m | natural | 0.8699 | [0.8624, 0.8771] | +3.125 +- 0.052 |
| base52m | random | 0.6068 | [0.5961, 0.6174] | +9.383 +- 0.053 |
| base52m | natural | 0.8378 | [0.8296, 0.8457] | +3.185 +- 0.053 |
| ctrl126m | random | 0.0000 | [0.0000, 0.0005] | -0.000 +- 0.004 |
| ctrl126m | natural | 0.0001 | [0.0000, 0.0007] | +0.004 +- 0.005 |

By construction the first copy is unpredictable, so its acc1 sits at the chance floor 1/16384 = 0.000061; `gain` is the second-copy log-probability minus that floor.

### Ablation detail (descriptive)

C3 is registered on the craft model only. The base is shown because the same manipulation there is informative: it says whether the top heads carry the behaviour in both models, not just in the bigger one.

| model | set | heads | gain (random) | rel. drop | val loss | rel. rise |
|---|---|---|---|---|---|---|
| craft126m | top | L6H6, L10H1, L8H8 | +2.74 | 71.1% | 3.3643 | +2.6% |
| craft126m | placebo | L6H1, L3H6, L14H7 | +9.41 | 1.0% | 3.2839 | +0.2% |
| base52m | top | L9H0, L9H6, L10H1 | +2.01 | 78.6% | 3.6865 | +4.3% |
| base52m | placebo | L4H0, L2H4, L9H5 | +9.24 | 1.5% | 3.5662 | +0.9% |

Both models lose most of the copying when their three strongest induction heads are zeroed, and both keep working on English: the manipulation is causal and specific in the 44M model too. The craft model's natural-family acc1 falls 0.8699 -> 0.5102 and the base's 0.8378 -> 0.4302, i.e. English stays far more predictable than the random repeat, which is what a copy-specific ablation should do.

### One head at a time (exploratory, A2)

Same 128 random sequences, same seed; only one head ablated at a time. This addendum was written before the data existed and registers no verdict.

| model | ablated head | excess | gain | rel. gain drop | acc1 | acc1 drop |
|---|---|---|---|---|---|---|
| craft126m | L6H6 | 0.826 | +4.13 | 56.5% | 0.0651 | 59.0 pp |
| craft126m | L10H1 | 0.658 | +9.24 | 2.8% | 0.6184 | 3.7 pp |
| craft126m | L8H8 | 0.590 | +9.45 | 0.5% | 0.6462 | 0.9 pp |
| base52m | L9H0 | 0.848 | +5.56 | 40.7% | 0.1634 | 44.3 pp |
| base52m | L9H6 | 0.502 | +9.01 | 4.0% | 0.5267 | 8.0 pp |
| base52m | L10H1 | 0.480 | +8.72 | 7.1% | 0.5138 | 9.3 pp |

The circuit is neither fully serial nor redundant: in the craft model L6H6 alone removes 57% of the copying while the other two remove 0.5%-2.8%, and the joint ablation removes more than any single head. One dominant induction head plus weaker copies is the picture in both models, and the dominant head is stronger in the 126M (57% vs 41%).

Caveat: zeroing an attention head removes its output from the residual stream, so a downstream head that reads what it wrote is hit twice. This measures necessity of the head's *output*, not composition. No activation patching was done.

## Reading

**The circuit is there and it is doing the work.** The craft model copies a repeated random sequence at 65.5% top-1 against a 0.006% chance floor, and the three heads that carry it are induction heads by the strict test: their attention goes to the position after the previous occurrence (ind 0.83) and not to the aligned same-token position (dup 0.01). Zeroing them costs 71% of the copying while raising English val loss by only 2.6%, so the effect is specific, not 'the model broke'. A random-init model of the same shape scores 0.0000 and 0.0001: the read is not measuring itself.

**Scale at a fixed token budget buys very little here.** The 126M copies 4.8 percentage points better than the 43.7M model (0.6551 vs 0.6068) and its gain is +0.12 nats [+0.05, +0.19]. The interval excludes zero, so the registered direction holds, but both models sit close to the ceiling of log(16384) = 9.70 nats, which compresses the gain metric: the honest effect size is the few-percent accuracy gap, not a large behavioural difference.

**The headline is a negative result about emergence.** The 43.7M model, trained on exactly the same 1,474,560,000 tokens, already has a dominant induction head (L9H0, excess 0.848) that is *stronger* than the 126M's best (L6H6, 0.826). The induction circuit is not a threshold crossed between 44M and 126M at this data budget; it is already present and deployed at 43.7M. What the 126M adds is a larger *number* of induction-capable heads (19 with excess >= 0.10 vs 5), not a stronger single head.

## What P5 does not establish

- **Not a scaling curve.** One seed per model, and the two checkpoints differ in depth and width together (11L/8H/512d vs 16L/12H/768d). 'Scale' here means this pair, at this token budget.
- **Not a composition proof.** That a previous-token head feeds an induction head is inferred from the layer ordering, the prev/ind statistics and the ablation; no activation patching or weight-level circuit analysis was done.
- **Not a general capability claim.** Copying a repeat is one probe. Nothing here says the model does in-context learning on tasks.
- **Gain is not comparable across families.** The natural-family gain (~3.1 nats) is smaller than the random-family gain (~9.5) because English is already predictable on the first copy; the accuracy columns are the comparable ones.

## Cost

**0 GPU-hours, $0.** All three registered reads plus the exploratory single-head passes ran on this laptop's CPU (float32, 8 threads) in ~15 min total. The reads took 11.0 min (craft 7.1, base 2.7, control 1.3); the six single-head passes took 3.5 min. The checkpoints, val.bin and tokenizer were already local, so this experiment consumed no Kaggle quota at all.

## Provenance

- read code `eval/p5_induction.py` sha256 `f226d72380094e96...` — the file that produced all three JSONs. The script gained two descriptive aggregates (`acc1_first`, `logp_first`) between the first craft run and the base run; no measured quantity changed, and the full craft read was re-executed with this exact file, reproducing every number (acc1 0.6551, gain +9.503, same heads, same ablation values).
- craft sha256 `e6d9fd6077297de5...` (prereg expects `e6d9fd6077297de5...`, match: True)
- base sha256 `55b1755614509ee2...`, 11L/8H/512d. The registered label `base52m` is kept for traceability; the true unique parameter count is 43,724,288 (amendment A1, tied embedding was counted twice).
- params: craft 125,854,464; base 43,724,288; control 125,854,464
- steps: craft 45,000; base 45,000; control 45,000
- determinism: the craft read was executed to completion twice (once before the descriptive-field addition, once after) after an interrupted partial run; both complete runs produced acc1 0.6551 and gain +9.503, and the partial matched where it overlapped, so the read is deterministic at this seed.

Thresholds are from `P5_PREREG.json`. The pre-registration exposure (a 16-sequence timing smoke that printed head-level excess before the prereg was filed) is recorded there; D1-D3 are descriptive for exactly that reason.
