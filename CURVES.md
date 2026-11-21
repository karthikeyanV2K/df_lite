# Training curves: 44M base vs 126M craft

Regenerate with `python scripts/curve_compare.py`. Sources are the raw Kaggle logs; nothing here is recomputed from the models.

![loss curves](data/curves/loss_curves.png)

## The setup, in one table

| | 44M base | 126M craft |
|---|---|---|
| params | 43,724,288 (11L/8H/512d) | 125,854,464 (16L/12H/768d) |
| tokens | 1,474,560,000 | 1,474,560,000 |
| tokens per step | 32,768 | 32,768 |
| optimizer steps | 45,000 | 45,000 |
| lr | 6e-4 peak, warmup 300, cosine to 6e-5 | 6e-4 peak, warmup 1000, cosine to 6e-5 |
| corpus / tokenizer | identical (same sha256 26b1f9c6…) | identical |
| hardware | 2x T4, ~44,000 tok/s | 2x T4, ~20,300 tok/s |
| wall clock | ~100 min (leg 1) + ~7.6 h (leg 2) | 11.01 h + 9.38 h |
| final harmonized val | **3.5340** | **3.2787** |

## Training loss at fixed token checkpoints

The live-batch column is one noisy 32,768-token batch; the smoothed column is the mean over the logged steps within +/-250 steps (11 points). Read the trend, not the single batch.

| step | tokens | base (live) | craft (live) | base (smooth) | craft (smooth) | gap (smooth) |
|---|---|---|---|---|---|---|
| 500 | 16M | 6.7071 | 6.8999 | 6.7957 | 7.0328 | -0.2371 |
| 1,000 | 33M | 5.3863 | 5.6938 | 5.5065 | 5.5660 | -0.0595 |
| 2,000 | 66M | 4.8004 | 4.5940 | 4.7525 | 4.5729 | +0.1796 |
| 5,000 | 164M | 4.3017 | 4.2194 | 4.2976 | 4.1383 | +0.1592 |
| 10,000 | 328M | 4.0549 | 3.7795 | 4.0692 | 3.8538 | +0.2154 |
| 15,000 | 492M | 3.9250 | 3.6565 | 3.9519 | 3.7527 | +0.1992 |
| 20,000 | 655M | 3.8232 | 3.4937 | 3.8532 | 3.5765 | +0.2767 |
| 25,000 | 819M | 3.9009 | 3.5472 | 3.8215 | 3.5607 | +0.2608 |
| 30,000 | 983M | 3.5547 | 3.7289 | 3.7389 | 3.5126 | +0.2262 |
| 35,000 | 1147M | 3.8423 | 3.6315 | 3.7154 | 3.4932 | +0.2222 |
| 40,000 | 1311M | 3.6279 | 3.2404 | 3.7104 | 3.4303 | +0.2801 |
| 45,000 | 1475M | 3.5312 | 3.5171 | 3.5260 | 3.3937 | +0.1323 |

## Validation loss at the same checkpoints

| step | tokens | base 44M | craft 126M | gap |
|---|---|---|---|---|
| 1,000 | 33M | 5.4506 | 5.4850 | -0.0344 |
| 2,000 | 66M | 4.6359 | 4.5161 | +0.1198 |
| 5,000 | 164M | 4.1525 | 4.0667 | +0.0858 |
| 10,000 | 328M | 4.0153 | 3.8062 | +0.2091 |
| 15,000 | 492M | 3.8683 | 3.6450 | +0.2233 |
| 20,000 | 655M | 3.8031 | 3.5612 | +0.2419 |
| 25,000 | 819M | 3.6958 | 3.4411 | +0.2547 |
| 30,000 | 983M | 3.6687 | 3.3763 | +0.2924 |
| 35,000 | 1147M | 3.5650 | 3.3832 | +0.1818 |
| 40,000 | 1311M | 3.5545 | 3.3512 | +0.2033 |
| 45,000 | 1475M | 3.5524 | 3.2476 | +0.3048 |

## Reading the curves

- **Validation loss is the honest signal: the craft model is below the base at 44 of the 45 common evaluations.** The only exception is step 1,000 (5.4850 vs 5.4506) - the very first evaluation, before the craft model's learning rate reaches its peak. From step 2,000 onward it is lower at every single check.
- **The validation gap grows with the budget, it does not close.** +0.120 nats at 66M tokens, +0.209 at 328M, +0.255 at 819M, +0.203 at 1,311M, +0.305 at the end - maximum 0.323 at step 41,000. A capacity advantage that is still widening at the end of the budget is a model that has not yet spent its capacity.
- **The train-loss curves cross at step 1,200** (39M tokens, 3% of the budget), and from there the smoothed craft curve is below the base at 100% of logged steps in every later phase. Mean smoothed gap by phase: 0-2000 -0.064, 2000-10000 +0.178, 10000-25000 +0.240, 25000-45000 +0.261.
- **The early base lead is a learning-rate artefact, not a capacity finding.** The base warms up to its 6e-4 peak by step 300; the craft model only reaches 6e-4 at step 1,000 (P4 registered warmup 1000 for the craft run). The crossover at step 1,200 lands exactly when the craft's LR arrives at the base's, so the first 39M tokens of the comparison are schedule-confounded and cannot be read as 'the smaller model learns faster'.
- **The end-state difference is small in loss and large in text.** 0.305 nats on the in-training estimator (0.255 nats on P4's harmonized one: 3.2787 vs 3.5340) sounds small; the generated text is the honest read of what changed.
- **The single-step train loss is too noisy to end on.** At step 45,000 the live-batch train-loss gap is +0.0141 while the validation gap is +0.305. Same step, same model, two numbers that disagree by a factor of 20 - which is why the curve tables carry both.
- **Neither resume breaks the curve.** The base resumed at step 8,189 (val 4.0267 at 8,000 -> 4.0907 at 8,500 -> 3.9975 at 9,000) and the craft at 24,168 (3.504 at 24,000 -> 3.4411 at 25,000). The base's +0.064 blip is inside the eval-to-eval noise band; the craft improves across its own boundary.

## The warmup confound, in numbers

| step | base lr | base loss | craft lr | craft loss |
|---|---|---|---|---|
| 50 | 1.00e-04 | 9.0025 | 3.00e-05 | 9.3456 |
| 100 | 2.00e-04 | 8.5627 | 6.00e-05 | 8.6701 |
| 300 | 6.00e-04 | 7.5383 | 1.80e-04 | 8.1551 |
| 500 | 6.00e-04 | 6.7071 | 3.00e-04 | 6.8999 |
| 1,000 | 5.99e-04 | 5.3863 | 6.00e-04 | 5.6938 |
| 1,200 | 5.98e-04 | 5.2434 | 6.00e-04 | 5.2156 |
| 1,500 | 5.96e-04 | 4.8873 | 6.00e-04 | 4.8787 |
| 2,000 | 5.92e-04 | 4.8004 | 5.99e-04 | 4.5940 |

Everything up to step 1,000 is a comparison of two different learning rate schedules, not of two different models.

## Throughput on the same hardware

| | median tok/s | wall-clock for the same 1.47B tokens (from median tok/s) |
|---|---|---|
| 44M base | 44,128 | 9.3 h |
| 126M craft | 20,328 | 20.1 h |

The 126M costs **2.17x** the wall time per token for the same 2x T4. That is the price of the capacity that produces the val-loss gap.

## What the curves do NOT show

- One seed each; no error bars over seeds, so 'the 126M curve is always below the 44M curve after step 2,000' is a statement about these two runs, not a population claim.
- The two models differ in depth and width at once, so 'capacity' here is not isolated to a single dimension.
- The two runs also differ in warmup length (300 vs 1,000 steps), so the first ~2% of the budget is not a like-for-like comparison.
- Train loss is measured on the live batch and is noisy at the single-step level; the validation column every 500 steps is the smoother signal.
