# P6a - which decoder stops the loops (measured, not folklore)

The failure: under **greedy** decoding both checkpoints collapse into repeated
text. The project fought repetition on the *training* side before and that did
not touch this failure - this one is an **argmax attractor**, and P5 found its
mechanism: a two-head induction circuit that copies a repeated context, verified
causal by ablation (`P5_RESULT.md`).

Everything below is measured on the two existing checkpoints (no training, 0
GPU-h). Protocol: the 20 registered prompts, `max_new 150`, seed 777123, the
KV-cached sampler in `eval/fast_sample.py` (validated against `GPT.forward`:
prefill logits within 7.6e-06, identical greedy token ids, and it reproduces
P4's published craft completion exactly).

Raw data: `data/curves/decode_sweep_craft.json`, `data/curves/decode_sweep_base.json`.
Metric audit: `data/curves/metric_audit.json` (script `scripts/metric_audit.py`).

## The headline

| | craft 126M | base 44M |
|---|---|---|
| greedy: share of generated 4-grams that are copies of its own earlier text | **0.707** | **0.747** |
| greedy: share of generated 8-grams that repeat | **0.660** | **0.707** |
| greedy: every completion contains a repeated 8-gram | **20/20** | **20/20** |
| greedy: longest repeated phrase, mean | **37.1 words** | **38.1 words** |
| greedy: sentences that are the most common one (>50% of the text) | 30% | 35% |

That is the same number as P5's circuit: the model's own output is its own
copying target. The induction circuit that lets it copy a repeated 64-token
window is what makes a loop self-sustaining.

## The fix is at decoding time, and it is free

Craft 126M, 20 prompts, max_new 150 (every number below is read straight out of
`data/curves/decode_sweep_craft.json`; `copy8` and `max_rep_phrase` come from
`data/curves/metric_audit.json`):

| decoder | loops (sentence) | sent_share | copy4 | copy8 | distinct-2 | words |
|---|---|---|---|---|---|---|
| greedy | 30.0% | 0.428 | 0.707 | 0.660 | 0.249 | 125 |
| temp 0.8 + top-k 50 | **0.0%** | 0.161 | 0.032 | 0.002 | **0.892** | 118 |
| temp 1.0 | **0.0%** | 0.172 | 0.001 | **0.000** | **0.985** | 110 |
| top-p 0.9, temp 1.0 | **0.0%** | 0.189 | 0.014 | 0.002 | 0.943 | 110 |
| top-p 0.92, temp 0.8 | **0.0%** | 0.155 | 0.070 | 0.035 | 0.843 | 120 |
| min-p 0.05, temp 1.0 | **0.0%** | 0.175 | 0.021 | 0.006 | 0.910 | 114 |
| typical-p 0.9, temp 1.0 | **0.0%** | 0.172 | 0.001 | **0.000** | 0.985 | 110 |
| rep-penalty 1.2 + temp 0.8 + top-k 50 | **0.0%** | 0.139 | 0.020 | 0.001 | 0.907 | 121 |
| no-repeat-4gram + temp 0.8 + top-k 50 | **0.0%** | 0.179 | 0.010 | **0.000** | 0.911 | 117 |
| **no-repeat-8gram + greedy** (deterministic) | **0.0%** | 0.162 | 0.306 | 0.064 | 0.488 | 123 |
| no-repeat-8gram + temp 0.8 + top-k 50 | **0.0%** | 0.168 | 0.025 | 0.002 | 0.901 | 118 |
| min-p 0.1, temp 0.8 | 5.0% | 0.203 | 0.227 | 0.137 | 0.641 | 125 |
| sentence-level loop breaker | 30.0% | 0.428 | 0.707 | 0.660 | 0.249 | 125 |

The two "best" decoders by the word-level metric (how long is the longest
repeated phrase, and what share of the text is a repeated 8-gram):

| decoder | max repeated phrase (words) | completions with a repeated 8-gram | words inside a repeated 8-gram |
|---|---|---|---|
| greedy | 37.1 | 20/20 | 0.832 |
| temp 1.0 | 1.9 | 0/20 | 0.000 |
| temp 0.8 + top-k 50 | 4.6 | 4/20 | 0.026 |
| no-repeat-8gram + greedy | 9.4 | 16/20 | 0.334 |
| sentence-level loop breaker | 37.1 | 20/20 | 0.832 |

Base 44M behaves the same way (greedy 35% loops, copy4 0.747; every sampling
decoder 0-5%, copy8 0.000-0.143; `no_repeat_8gram` + greedy: 0% loops, copy8
0.094, longest repeated phrase 11.7 words).

**Recommendation: temperature 1.0 with top-k 50, or top-p 0.9.** The loops go
to zero, the self-copy rate goes to ~0, and the diversity doubles
(distinct-2 0.249 -> 0.89-0.99) at the same completion length.

**If you need determinism** (same prompt -> same text, e.g. for regression
tests or reproducible research outputs), use `no_repeat_8gram`: it is the only
deterministic option that moves the needle at all - the loop flag goes to 0%,
copy8 falls from 0.660 to 0.064, and the longest repeated phrase falls from 37
words to 9. But it is a *partial* fix, not a complete one: copy4 stays at 0.306
(sampling gets 0.001-0.032), 16 of 20 completions still contain a repeated
*word* 8-gram, and distinct-2 only reaches 0.488. The reason is granularity -
the ban works on TOKEN 8-grams while the metric counts WORD 8-grams, so a
phrase can still repeat with a different tokenization.

## Two things the audit turned up that change the story

**1. The failure is phrase-level, so the sentence-level metric under-detects
it.** The craft model's Roman Empire completion repeats a three-sentence unit:

> The Roman Empire was founded by Constantine I in A.D. 330, after which
> Constantine I was deposed emperor by Constantine I in A.D. 330. <repeats>

The sentence splitter breaks that unit at "A.D.", so the most common *sentence*
is only 30% of the text and the completion is called "not looped" - while every
completion contains a repeated 8-gram and the longest repeated phrase averages
**37 words**. The sentence-level loop breaker written for this sweep therefore
never fires: its output is byte-identical to plain greedy on every prompt
(all deltas exactly 0.000). The word-level metrics do not have this failure
mode, and `copy8` separates greedy from sampling with a 0.66 gap against
sent_share's 0.22-0.29.

This is why P6's primary gate uses `copy8`, not the sentence share
(`P6_PREREG.json`, amendment A2).

**2. The phrase-level ban is the only deterministic fix that works at all.**
`no_repeat_8gram` bans any token that would complete an 8-gram already
present - the same rule the training-side penalty uses, applied at decode time.
It is the only intervention in the table that removes the loop while keeping
greedy's determinism (the sentence-level breaker cannot fire at all). But it is
partial: it removes ~90% of the 8-gram copying and cuts the longest repeated
phrase from 37 words to 9, yet copy4 stays at 0.306 and 16 of 20 completions
still contain a repeated *word* 8-gram, because the ban operates on token
8-grams and the metric counts word 8-grams. Determinism without repetition
means paying for a partial fix; sampling is the complete one.

## Why not fix it in training?

Because the mechanism that sustains the loop is the mechanism that makes the
model able to copy, and P5 proved that circuit is causal (zero-ablating its
top-3 heads removes 71% of the copying and costs 2.6% of val loss). A
training-side penalty that says "do not copy a repeated context" suppresses
exactly that circuit.

So P6 (preregistered, `P6_PREREG.json`) runs the training-side counterfactual
properly: four arms from the same craft checkpoint, same data windows in the
same order, same schedule, only the penalty term differs - A0 (control, no
penalty), A1 (lambda 16, k 8, primary), A2 (lambda 4, k 8), A3 (lambda 16,
k 16). The gates are registered before any arm is trained, and the
interpretation table is fixed in advance for all four outcomes of
"loop broken?" x "circuit survived?".

Expected cost: ~4 h of Kaggle wall-clock (2x T4, 4 arms x 2,000 steps x 32,768
tokens) and 0 GPU-h for the reads. The decoding fix above is free and can be
used now.

## Caveats

- **Loop rates depend on the protocol.** 10/20 at 200 tokens under P4's own
  criterion, 7/20 with the 0.5 sentence-share criterion at 200 tokens, 6/20 at
  150 tokens. Any comparison states its protocol; this table is max_new 150
  with the 0.5 criterion, and the `copy8` column is protocol-stable.
- **No quality metric is claimed.** A model scores its own text well precisely
  when the text is repetitive, so loss under the generator is not a judge here.
  The samples are published for eyeballing: `data/curves/decode_sweep_*.json`
  holds every completion of every strategy.
- **Sampling raises the risk of nonsense, not just of repetition.** The 126M
  model is small; at temperature 1.0 it produces fluent-looking but frequently
  factually empty text. For a research instrument that is the right trade;
  for factual use, temperature 0.8 with top-k 50 is the safer default.
- **These are two checkpoints.** The conclusion "sampling removes the loop"
  is measured on the 44M base and the 126M craft model, both trained on the
  same 1.47B tokens. It has not been tested on a larger model, and there is no
  reason to expect it to change.
