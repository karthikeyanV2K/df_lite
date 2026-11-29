# P7 - a decode-time intervention on the induction circuit

**Question.** P6 concluded that "the loop and the copy are the same circuit at this scale", from two stacked inferences: a training-side penalty broke the loop, and the same penalty destroyed the P5 induction circuit. A sceptic can say the penalty broke the loop for some other reason and the circuit died as a side effect.

**P7 removes the confound.** No training, no penalty, no weight change. The induction heads' attention rows are zeroed at decode time and the loop is measured again. The only difference between two arms is which attention rows are zeroed.

**Protocol.** 20 registered prompts, greedy, max_new 200, seed 777123, CPU, float32. Primary metric: copy8 (word-level 8-gram repetition share). Paired bootstrap, 10000 resamples, seed 987654.

## The gates

| gate | what it asks | result |
|---|---|---|
| G0 | implementation validity | **PASS** (selftest 32 passed, 0 failed; 6 files hash-matched (not stale); the explicit control is byte-identical to P6's published SDPA baseline on 20/20 prompts) |
| G1 | PRIMARY: the loop is broken by the unconditional top-3 ablation | **FAIL** (copy8 delta -0.039 [-0.176, +0.092]) |
| G2 | specificity: the placebo does NOT break the loop | **PASS** (placebo copy8 delta -0.057 [-0.118, +0.013]) |
| G3 | mechanism: the induction gain is actually removed | **PASS** (top-3 gain reduction +71.1%, placebo +1.0%) |
| G4 | no collateral damage from the conditional arm | **PASS** (identical up to the first trigger step on 20/20 prompts) |
| G5 | the mechanism fired on the model's distribution | **PASS** (p(target) at k=8 copy positions 0.4270 vs control 0.8363) |

## The dose ladder (registered rule)

| arm | Δ copy8 | 95% CI | direction resolved? | materiality (−0.20) met? | G1 |
|---|---|---|---|---|---|
| C1a | -0.082 | [-0.179, +0.012] | no | no | **FAIL** — the direction is unresolved |
| C1b | -0.039 | [-0.176, +0.092] | no | no | **FAIL** — the direction is unresolved |
| C1c | -0.193 | [-0.337, -0.048] | yes | no | **FAIL** — the direction is resolved but the effect is smaller than the registered materiality threshold |

*The dose-response rule fires only when a ladder arm **passes** G1 while the primary does not. A ladder arm whose CI excludes zero but whose effect is below the registered materiality threshold is a **G1 FAIL with the magnitude reported**, exactly as the registration's `partial_result_rules` require.*

## The verdict

**P6's CENTRAL CLAIM IS WRONG AND MUST BE CORRECTED IN PUBLIC.** The circuit was demonstrably removed (G3) and removing it did not break the loop (G1), while removing a random set of heads of the same size did nothing (G2). The loop is NOT the copy circuit; it is a broader argmax attractor. P6's registered verdict row G1_PASS / G3_FAIL is NOT supported and must be corrected in PAPER.md, README.md and LESSONS.md.

## The arms

| arm | what it is | loop | copy8 | max rep phrase (words) | sent_share | distinct-2 | words |
|---|---|---|---|---|---|---|---|
| C0 | control (explicit path, no ablation) | 35.0% | 0.746 | 40.0 | 0.455 | 0.189 | 166 |
| C1a | unconditional top-1 | 40.0% | 0.664 | 38.9 | 0.461 | 0.236 | 169 |
| C1b | UNCONDITIONAL top-3 (PRIMARY) | 60.0% | 0.707 | 37.8 | 0.565 | 0.215 | 168 |
| C1c | unconditional top-8 | 50.0% | 0.553 | 36.5 | 0.544 | 0.305 | 167 |
| C2a | conditional top-1 | 40.0% | 0.717 | 39.0 | 0.465 | 0.197 | 167 |
| C2b | conditional top-3 | 35.0% | 0.701 | 39.0 | 0.428 | 0.200 | 166 |
| C2c | conditional top-8 | 30.0% | 0.553 | 34.3 | 0.405 | 0.253 | 162 |
| C3a | placebo size 1 | 40.0% | 0.702 | 40.0 | 0.486 | 0.217 | 172 |
| C3b | placebo size 3 (= P5's registered placebo) | 50.0% | 0.689 | 39.4 | 0.528 | 0.220 | 166 |
| C3c | placebo size 8 | 55.0% | 0.730 | 39.4 | 0.556 | 0.195 | 176 |
| R1 | no_repeat_4gram (registered decode-time reference) | 0.0% | 0.004 | 6.5 | 0.080 | 0.541 | 175 |

*The `words` column counts whitespace-separated tokens; P6's published numbers count `[A-Za-z']+` matches. On these completions the two differ by 0.35 words out of 166 (P6: 166.45, here: 166.1). Every other metric matches P6's published craft baseline EXACTLY, to the last digit.*

## The comparisons against the control C0

| arm | copy8 delta (PRIMARY) | 95% CI | max-rep-phrase delta | loop rate delta | McNemar p | identical texts |
|---|---|---|---|---|---|---|
| C1a | -0.082 | [-0.179, +0.012] | -1.1 | +5.0% | 1.0000 | 1/20 |
| C1b | -0.039 | [-0.176, +0.092] | -2.2 | +25.0% | 0.1250 | 1/20 |
| C1c | -0.193 | [-0.337, -0.048] | -3.5 | +15.0% | 0.4531 | 1/20 |
| C2a | -0.029 | [-0.053, -0.007] | -1.0 | +5.0% | 1.0000 | 9/20 |
| C2b | -0.045 | [-0.074, -0.020] | -1.0 | +0.0% | 1.0000 | 8/20 |
| C2c | -0.193 | [-0.285, -0.113] | -5.7 | -5.0% | 1.0000 | 3/20 |
| C3a | -0.044 | [-0.100, +0.001] | +0.0 | +5.0% | 1.0000 | 6/20 |
| C3b | -0.057 | [-0.118, +0.013] | -0.6 | +15.0% | 0.4531 | 2/20 |
| C3c | -0.015 | [-0.127, +0.088] | -0.7 | +20.0% | 0.2188 | 1/20 |
| R1 | -0.742 | [-0.806, -0.671] | -33.5 | -35.0% | 0.0156 | 0/20 |

## Per-prompt behaviour — a fix or a coin flip?

| arm | better | worse | unchanged | worst single prompt | best single prompt |
|---|---|---|---|---|---|
| C1a | 13 | 6 | 1 | -0.601 | +0.408 |
| C1b | 10 | 9 | 1 | -0.720 | +0.445 |
| C1c | 15 | 4 | 1 | -0.920 | +0.428 |
| C2a | 8 | 2 | 10 | -0.156 | +0.052 |
| C2b | 10 | 1 | 9 | -0.180 | +0.022 |
| C2c | 17 | 0 | 3 | -0.709 | +0.000 |
| C3a | 9 | 4 | 7 | -0.428 | +0.113 |
| C3b | 14 | 4 | 2 | -0.312 | +0.399 |
| C3c | 10 | 9 | 1 | -0.653 | +0.408 |
| R1 | 20 | 0 | 0 | -0.917 | -0.395 |

*A treatment that made **0 of 20** prompts worse is a different kind of object from one that made 9 worse and 10 better. The latter is a reshuffle; the former is a safe nudge.*

## The circuit read (G3) - P5's protocol, random family, n_seq 128, L 64, seed 50505

Control: induction gain **+9.503**, second-copy accuracy 0.6551.

| head set | induction gain | gain reduction | second-copy acc1 |
|---|---|---|---|
| top1 | +4.133 | +56.5% | 0.0651 |
| top3 | +2.745 | +71.1% | 0.0176 |
| top8 | +0.917 | +90.4% | 0.0005 |
| placebo1 | +9.217 | +3.0% | 0.6218 |
| placebo3 | +9.408 | +1.0% | 0.6479 |
| placebo8 | +9.549 | -0.5% | 0.6483 |

## The copy-pressure read (G5) - 6 val windows, seed 20261120, k = 8

| head set | positions | p(target) | median | greedy = copy | runner-up |
|---|---|---|---|---|---|
| control (explicit) | 135 | 0.8363 | 0.9220 | 0.942 | 0.0689 |
| top1 | 135 | 0.4824 | 0.4944 | 0.669 | 0.1486 |
| top3 | 135 | 0.4270 | 0.3709 | 0.628 | 0.1553 |
| top8 | 135 | 0.3261 | 0.2183 | 0.465 | 0.2003 |
| placebo3 | 135 | 0.8189 | 0.9147 | 0.955 | 0.0726 |

## The conditional arms' collateral damage (G4)

| arm | prompts where the trigger fired | prompts where it never fired | identical up to the first trigger | violations |
|---|---|---|---|---|
| C2a | 20 | 0 | 20/20 | 0 |
| C2b | 20 | 0 | 20/20 | 0 |
| C2c | 20 | 0 | 20/20 | 0 |

## Reproduction

```
python scripts/p7_selftest.py
python scripts/p7_run.py --arms C0 C1a C1b C1c C2a C2b C2c C3a C3b C3c R1
python scripts/p7_run.py --circuit --g5
python scripts/p7_run.py --report
python scripts/p7_report.py
```
