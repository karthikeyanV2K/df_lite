# df_lite — a from-scratch English LM as a *research instrument*

**<https://github.com/karthikeyanV2K/df_lite>** — the code, the paper, every
preregistration and every result are public here. The corpus and the
checkpoints are public Kaggle datasets. Nothing needs an account.

Two autoregressive transformers, trained from scratch on an identical corpus with an
identical tokenizer and an **identical token budget of 1,474,560,000 tokens**,
differing only in capacity (43,724,288 vs 125,854,464 parameters).

Everything here was produced on **Kaggle's free GPU tier** — 30 GPU-hours a week,
$0 spent, and a standing prohibition on using the family laptop's GPU. The model
was built as an **instrument for controlled experiments**, not as a product: small
enough to read on a laptop, cheap enough to re-run, simple enough that every
parameter and every mechanism can be accounted for.

> **The headline is not the model.** It is that three questions usually answered
> by assertion were answered by measurement, and one of the three came out
> **negative**.

---

## The three findings

| # | Question | Answer | Evidence |
|---|---|---|---|
| **P4** | Does capacity at a fixed token budget produce a measurable behavioural change? | **Yes, and the gap grows.** −0.2553 nats on a harmonized evaluator; the sign is stable across **44 of 45** common evaluations; the magnitude *widens* across the budget rather than closing | `P4_RESULT.md` |
| **P5** | Is the induction head an *emergent* property of scale? | **No.** At 43.7M the model already has a dominant induction head whose measured strength **exceeds** the 126M model's best (excess 0.848 vs 0.826). Scale at this budget adds more *weak* heads (19 vs 5), not a stronger one | `P5_RESULT.md` |
| **P6a** | Is degenerate repetition a training defect to be fixed by a training penalty? | **No — and the fix is free.** Greedy decoding produces a repeated 8-gram in **20/20** completions. Temperature 1.0 + top-k 50 drives the self-copy rate to **~0 at zero training cost**, because the failure is an **argmax attractor**, not a corrupted representation | `PAPER.md` §5, `data/curves/DECODE_SWEEP.md` |

**P6's training-side counterfactual is preregistered and running** — four arms, a
control, a paired bootstrap with 10,000 resamples, and thresholds fixed before any
arm was trained (`P6_PREREG.json`, amendments A1–A10, all filed before the first
step).

### The fourth finding — the one most worth stealing

> **A gate that reports success while the thing it guards is wrong is worse than
> no gate.**

**Fourteen** such gates were found and fixed in this project. Including one that
wrote `leak_found: false` into a corpus manifest while a real train/eval leak ran
through the data; one that passed a Kaggle notebook whose embedded modules could
not be imported; one whose "guard" was a **tautology** — `(p.parent / 'x').name != 'x'`
is false for every possible parent, because `.name` is the last component of a path
*construction*, not an existence check; and one that checked a string in a
metadata file that the server **never reads**.

The recipe we converged on: **check the artefact, not the report; prove every fix
against the real artefact; give every gate a negative control; make staleness
detectable; and make the unknown case a failure.**

See [`PAPER.md`](PAPER.md) §7 — the fullest write-up.

---

## Start here

| If you want… | Read |
|---|---|
| The whole thing, in order | [`PAPER.md`](PAPER.md) |
| What to read if you have 10 minutes | `PAPER.md` abstract + §7 |
| The preregistered experiments and their verdicts | `P*_PREREG.json`, `P*_RESULT.md` |
| How to hand this to someone else | [`FAMILY_HANDOVER.md`](FAMILY_HANDOVER.md) |
| The knowledge, written to be taught | [`KNOWLEDGE_TRANSFER.md`](KNOWLEDGE_TRANSFER.md) |
| Everything the project knows about running science on free compute | [`CODEBASE_ANALYSIS.md`](CODEBASE_ANALYSIS.md) |
| The critique of the entire project | [`AUDIT.md`](AUDIT.md) |

---

## What is in the repository

```
model/gpt.py              decoder-only Transformer: RMSNorm, RoPE, SwiGLU, tied embeddings
train/train.py            the original training + exact-match evaluation
train/pretrain_ul.py      the P6 trainer - re-implements the forward instead of editing gpt.py
eval/p5_induction.py      the induction-circuit read (C1-C6)
eval/fast_sample.py       KV-cached sampler, 26 tok/s on 126M, bit-identical outputs
scripts/                  every gate, proof script and report generator
runs/                     the proof scripts that demonstrate the failures were real
data/curves/              the raw read outputs behind every number in the paper
kaggle/                   the push-ready notebooks
```

`model/gpt.py` was **not modified for any experiment**. The P6 trainer re-implements
the forward pass and a selftest proves CE and logit equality to **0.00e+00**.

### Reproducing it

Everything needed to reproduce the published results is **public** — no
account, no token, no quota:

```powershell
# the corpus (4,000,000,000 B train.bin + val.bin + the 16k BPE tokenizer)
python -m kaggle datasets download karthikeyanv2k/p6-lm44m-pretrain-data -p .
# the checkpoints: the 126M craft model and the 44M base model
python -m kaggle datasets download karthikeyanv2k/p4-craft-ckpts -p .
```

| Kaggle dataset | What | Size |
|---|---|---|
| [`karthikeyanv2k/p6-lm44m-pretrain-data`](https://www.kaggle.com/datasets/karthikeyanv2k/p6-lm44m-pretrain-data) | the tokenized corpus — `train.bin`, `val.bin`, `tokenizer.json` | 3.14 GB |
| [`karthikeyanv2k/p4-craft-ckpts`](https://www.kaggle.com/datasets/karthikeyanv2k/p4-craft-ckpts) | the 126M craft checkpoint and the 44M base checkpoint | 1.38 GB |
| [`karthikeyanv2k/p3-common`](https://www.kaggle.com/datasets/karthikeyanv2k/p3-common) | the P4/P5 read set | 0.5 MB |
| [`karthikeyanv2k/p2-common-readset`](https://www.kaggle.com/datasets/karthikeyanv2k/p2-common-readset) | the P2 read set | 1.0 MB |
| [`karthikeyanv2k/p2-seed31415-ckpts`](https://www.kaggle.com/datasets/karthikeyanv2k/p2-seed31415-ckpts) | the P2 seed-control checkpoints | 232 MB |

The hashes of every one of those files are pinned in `MANIFEST.md`, and
`data/p3_input_hashes.json` pins the corpus the checkpoints were actually
trained on. Verified with **no token at all**: the file lists are readable,
`val.bin` downloads, and its sha256 is byte-identical to the pinned value.

The gates and the proofs need no GPU:

```powershell
python scripts/p6_notebook_compile_check.py
python scripts/p6_push_check_selftest.py
python scripts/redact_private_identities.py --check
```

Training and the GPU read phase need Kaggle's free tier. The circuit read is
CPU-only and byte-identical to the GPU one.

---

## Two honest notes

**The model is worth approximately nothing as a product.** A 126M-parameter model
trained on 1.47B tokens of FineWeb is what it is. The value here is the
*instrument* and the *record*: preregistrations whose verdicts are already final,
and a body of hard-won procedural knowledge about running science on free compute
without being lied to by your own tooling.

**Third-party identifiers have been redacted.** Three Kaggle account names
belonging to other people (family members whose consent has not been obtained)
were replaced with stable pseudonyms in this repository and its history. No
threshold, seed, metric or verdict changed. The redaction is documented and
auditable in [`REDACTIONS.md`](REDACTIONS.md), and the map is re-derivable from the
owner's own machine with one command.

---

## Licence

CC0 1.0 Universal — see [`LICENSE`](LICENSE). This matches the licence already
declared on the project's Kaggle datasets, and places no restriction on reuse,
including commercial teaching use.
