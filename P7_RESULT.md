# P7 - a decode-time intervention on the induction circuit

**Question.** P6 concluded that "the loop and the copy are the same circuit at this scale", from two stacked inferences: a training-side penalty broke the loop, and the same penalty destroyed the P5 induction circuit. A sceptic can say the penalty broke the loop for some other reason and the circuit died as a side effect.

**P7 removes the confound.** No training, no penalty, no weight change. The induction heads' attention rows are zeroed at decode time and the loop is measured again. The only difference between two arms is which attention rows are zeroed.

**Protocol.** 20 registered prompts, greedy, max_new 200, seed 777123, CPU, float32. Primary metric: copy8 (word-level 8-gram repetition share). Paired bootstrap, 10000 resamples, seed 987654.

## The gates

| gate | what it asks | result |
|---|---|---|
| G0 | implementation validity | **FAIL** (selftest log not found; the explicit control is byte-identical to P6's published SDPA baseline on 20/20 prompts) |
| G1 | PRIMARY: the loop is broken by the unconditional top-3 ablation | **FAIL** (missing) |
| G2 | specificity: the placebo does NOT break the loop | **FAIL** (missing) |
| G3 | mechanism: the induction gain is actually removed | **FAIL** (missing) |
| G4 | no collateral damage from the conditional arm | **FAIL** (identical up to the first trigger step on 0/0 prompts) |
| G5 | the mechanism fired on the model's distribution | **FAIL** (missing) |

## The verdict

The ablation did not remove the circuit (G3 failed), so the experiment is uninterpretable. Reported as such, not as evidence about the loop.

## The arms

| arm | what it is | loop | copy8 | max rep phrase (words) | sent_share | distinct-2 | words |
|---|---|---|---|---|---|---|---|
| C0 | control (explicit path, no ablation) | 35.0% | 0.746 | 40.0 | 0.455 | 0.189 | 166 |

*The `words` column counts whitespace-separated tokens; P6's published numbers count `[A-Za-z']+` matches. On these completions the two differ by 0.35 words out of 166 (P6: 166.45, here: 166.1). Every other metric matches P6's published craft baseline EXACTLY, to the last digit.*

## The comparisons against the control C0

| arm | copy8 delta (PRIMARY) | 95% CI | max-rep-phrase delta | loop rate delta | McNemar p | identical texts |
|---|---|---|---|---|---|---|

## Reproduction

```
python scripts/p7_selftest.py
python scripts/p7_run.py --arms C0 C1a C1b C1c C2a C2b C2c C3a C3b C3c R1
python scripts/p7_run.py --circuit --g5
python scripts/p7_run.py --report
python scripts/p7_report.py
```
