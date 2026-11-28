# P6 runbook - running the training-side counterfactual on Kaggle

Everything needed is in the repo. The one thing that cannot be done from this
machine is the push itself: there is no Kaggle CLI and no `kaggle.json` here,
so the session has to be launched from an account that has one. That is also
the project's requirement - *any* Kaggle account with a GPU should be able to
run this, without the author's account.

**Read `P6_PREREG.json` first** (with amendments A1-A7). The thresholds,
the arms, the metric and the interpretation table are all fixed there, and
they are fixed BEFORE any arm is trained. Do not change them after the first
arm's `result.json` exists.

Amendments A5, A6 and A7 are **packaging only** - the import closure of the
notebook, the existence of the datasets it mounts, and the slug of the corpus
dataset. None of them changed a threshold, a metric, a prompt, a seed, the
penalty, the schedule, an arm, or the interpretation rule. No arm has been
trained.

## 0. What the session does

Four fine-tune arms from the same craft checkpoint, then one registered read:

| arm | lambda | k | role |
|---|---|---|---|
| A0 | 0 | 8 | control - identical code path, penalty off |
| A1 | 16 | 8 | primary treatment (registered) |
| A2 | 64 | 8 | high dose - the dose at which the local flip simulation says the argmax can change at a majority of the loop's copy positions |
| A3 | 64 | 16 | surgical at that pressure (fires on 0.37% of natural positions instead of 1.59%) |

Each arm: 2,000 optimizer steps x 32,768 tokens = 65,536,000 tokens, LR 6e-5
(50-step warmup, cosine to a 0.1x floor), batch 8 x accum 2 per GPU, 2x T4
DDP. Same data windows in the same order for every arm (seed 424243 + rank,
fresh stream, and the validation loop no longer touches that stream). The only
difference between arms is the penalty term.

Cost: ~51 min of training per arm at the craft run's measured 21,270 tok/s;
~4 h wall-clock for all four plus the read. The session trains A0 and A1
first, so the confirmatory pair is complete after ~2 h even if the rest is cut.

## 0b. What the loop-pressure measurement says (read this before pushing)

`scripts/loop_pressure.py` (CPU, 0 GPU-h, on the existing craft checkpoint)
measured the copy pressure **in the model's own output** - the place the
failure actually lives - rather than in natural text, where the ladder was
originally calibrated:

- the copy is the argmax at **100.0%** of the loop's copy positions (natural
  text: 94.2%), with p(target) median **0.953** (natural text: 0.836);
- the exact local flip simulation (shift the copy's logit to p*=1/(1+lambda),
  leave every other logit alone) says the argmax can change at **0.9%** of
  those positions at lambda=4, **20.2%** at lambda=16, **52.4%** at
  lambda=64, **77.3%** at lambda=256.

Two consequences, both registered in `P6_PREREG.json` (amendment A4):

1. **The pre-registered expectation is that A1 (lambda=16) FAILS G1.** It can
   flip the argmax at only ~20% of the loop's copy positions. The informative
   cell is A2 or A3 (lambda=64). A failure at A1 is therefore a measurement,
   not a puzzle.
2. **The ladder now straddles the window that matters** - "too weak to move
   the argmax" on one side, "strong enough to erase the copy capability" on
   the other (at lambda=64 the penalty owns ~72.5% of the gradient norm at
   copy positions, and the equilibrium p* falls to 0.015). That window is
   what the experiment exists to measure.

## 1. Stage, upload, check, then push

The kernel mounts **two datasets**. Both must EXIST on Kaggle and hold the files
the notebook globs for — a slug string in `kernel-metadata.json` is not enough,
and a dataset that exists under the wrong file name is just as fatal as one that
does not exist.

```powershell
cd X:\Ai\df_lite

# 1. STAGE + UPLOAD the corpus dataset (4 GB; hard links, no copy)
python scripts\stage_p6_corpus.py --stage
python scripts\stage_p6_corpus.py --upload
#    -> UPLOAD_VERIFY staged=4,000,000,000 on_kaggle=4,000,000,000
#    -> UPLOAD_VERIFY OK

# 2. PROVE the datasets exist and hold the right files (read-only)
python scripts\p6_dataset_check.py
#    -> P6 REMOTE DATASET CHECK PASS

# 3. regenerate the notebook and gate it (offline + remote)
python scripts\build_p6_kernel.py
python scripts\p6_push_check.py            # offline: hashes, arms, import closure
python scripts\p6_push_check.py --remote   # ALSO asks Kaggle what is really there
python scripts\p6_push_check_selftest.py   # the negative control, 6 cases

# 4. push
python -m kaggle kernels push -p kaggle\push_p6
```

**Do not skip step 1 or 2.** Both were found to be broken on 2026-11-28:

- `karthikeyanv2k/lm44m-pretrain-data` **did not exist** — not on the author's
  account and not on any of the other three. The corpus was only on the local
  disk. The kernel would have mounted nothing and died on
  `assert tok_hits, 'corpus not mounted'`, after the push and after the quota
  began to burn.
- `karthikeyanv2k/p4-craft-ckpts` **did** exist, but holds the checkpoint as
  `craft_ckpt.pt` at its **root**. The notebook globbed for
  `**/lm126m_craft/ckpt.pt`, which matches nothing in it. The dataset was there
  and the kernel still could not find it.

Three more traps in step 1:

- `kaggle datasets create` on an **existing** slug returns **rc=0 and does
  nothing**. `scripts/stage_p6_corpus.py` asks the API first and uses
  `datasets version` when the slug exists.
- A Kaggle dataset **title** must be unique across datasets *and notebooks*.
  The first attempt used `P6 44M pretrain corpus` and Kaggle refused it after
  the 3 GB zip had uploaded: *"The requested title ... is already in use by a
  notebook."* The slug was still free; only the title had to change.
- **The SLUG must be unique across datasets *and notebooks* too — and Kaggle
  reports a slug collision as a TITLE collision.** The real blocker was that
  `karthikeyanv2k/lm44m-pretrain-data` is the Phase-2 corpus-building
  **notebook**, so no dataset can ever own that slug. Changing the title
  cannot fix it; only a new slug can. The corpus therefore lives in
  `karthikeyanv2k/p6-lm44m-pretrain-data` (title `P6 LM44M pretrain data`).
  `scripts/slug_probe.py` and `scripts/slug_probe2.py` prove a slug+title
  pair can be created with a **1-byte** dataset — seconds instead of the ~20
  minutes a 3 GB upload costs. Run them before any large upload.

The corpus **bytes** are unchanged and are the registered ones: `train.bin`
4,000,000,000 B sha256 `a57430fc…`, `val.bin` 10,000,000 B sha256 `85f414dd…`
— exactly the hashes `data/p3_input_hashes.json` pins for the Phase-2 kernel
output the craft checkpoint was trained on, so the P6 arms continue from the
craft model on the same distribution.

`scripts/p6_push_check.py` verifies that every source embedded in the notebook
is byte-identical to the repo file, that every hash pinned in
`P6_PREREG.json` (the live amendment block) matches the repo, that the arms, the
lambda ladder, k, the schedule, the seeds and the read flags in the notebook
equal the registration, that the kernel metadata declares the GPU and the two
dataset sources, that the embedded set is **import-closed** (an AST scan, so a
module that cannot be imported cannot ship), and — with `--remote` — that the
datasets actually exist with the right file names. It exits non-zero on any
mismatch. Do not push if it fails.

`kaggle/push_p6/kernel-metadata.json` declares the two dataset sources it
needs:

- `karthikeyanv2k/p6-lm44m-pretrain-data` - the corpus (train.bin, val.bin, tokenizer)
- `karthikeyanv2k/p4-craft-ckpts` - the craft checkpoint (sha-verified in-kernel)

If your account cannot mount the author's datasets, edit `kernel-metadata.json`
to point at your own copies of those two datasets, or upload the craft
checkpoint to your own dataset - the notebook asserts the checkpoint's sha256
is `e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729`
before it trains anything, and refuses to run otherwise.

**Before you push, read the notebook.** It is 34 cells and every one of them
is readable. Cells 1-3 verify the inputs and run the trainer's selftest; if
the selftest fails the session stops before any GPU time is spent on training.

## 2. Watch it

```powershell
kaggle kernels status karthikeyanv2k/p6-anti-repetition-penalty
kaggle kernels output karthikeyanv2k/p6-anti-repetition-penalty -p kaggle\out_p6
```

> **The slug is derived from the TITLE, not from the `id` field.**
> `kernel-metadata.json` originally declared `karthikeyanv2k/p6-ul`, and Kaggle
> ignored it: the kernel was created at
> `karthikeyanv2k/p6-anti-repetition-penalty`, with one line of warning
> (*"Your kernel title does not resolve to the specified id"*) that is easy to
> miss. `kaggle kernels status karthikeyanv2k/p6-ul` answers *"wrong kernel
> slug"*. The declared id has been corrected, and
> `scripts/p6_push_check.py` now **fails** if the title does not slugify to the
> declared id (selftest case C8). Use the slug above.

The output contains:

- `runs/p6/A*/result.json`, `metrics.jsonl`, `ckpt.pt` - one directory per arm
- `runs/p6/A*_rank{0,1}.log` - both ranks' training logs
- `runs/p6/generation.json` - the generation read with the paired bootstrap and
  the exact McNemar test against the control A0
- `runs/p6/p5_<arm>.json` - the circuit read per arm (byte-identical to P5's)
- `runs/p6/copy_pressure_<arm>.json` - the mechanism probe (gate G5)
- `runs/p6/repeat_prevalence.json` - the corpus repeat rate inside the session
- `runs/p6/artefact_manifest.json`, `runs/p6/SESSION_STATE.json`

## 3. Read the result locally (0 GPU-h)

```powershell
cd X:\Ai\df_lite
python scripts\p6_report.py --runs kaggle\out_p6\dflite\runs\p6 --out P6_RESULT.md
```

That script renders the gate table from the JSONs and applies the
interpretation table registered in `P6_PREREG.json`. It does not decide
anything: a gate that fails is printed as FAIL.

Before trusting it, run its selftest (it is the reason the report path is
known to work):

```powershell
python scripts\p6_report_selftest.py
```

It builds synthetic session artefacts and checks that all four registered
G1 x G3 outcomes produce the four registered conclusions, that the G5 note
appears exactly when it should, that a drifting control fails G4 without
voiding A1-vs-A0, that an arm truncated below the registered 2,000 steps fails
G0, and that the copy-position rate is measured against the per-rank position
count. Eight scenarios, a second, no checkpoint touched.

To re-read a checkpoint on the laptop instead (CPU, 0 GPU-h, but slow - the
P5 read is ~15 min per checkpoint at 8 threads and ~45 min at 2):

```powershell
python eval\p5_induction.py --ckpt kaggle\out_p6\dflite\runs\p6\A1\ckpt.pt `
    --label A1 --out runs\p6\p5_A1.json `
    --val_bin kaggle\out_data\pretrain_data\val.bin `
    --n_seq 128 --L 64 --batch 16 --seed 50505 --eval_seed 12345 `
    --val_batches 20 --topk 3
```

## 4. The local dry run that already passed

The whole training path was smoke-tested on the laptop CPU against the real
corpus and the real checkpoint (3 steps, batch 1) before any GPU spend. It
found and fixed three real bugs: the copy mask was one position short (built
from `x` instead of the full window), the loss accumulators were Python floats
(which silently detached the graph), and the z-loss accumulator had the same
problem. The trainer's `--selftest` is the registered implementation gate and
must pass in the Kaggle session too.

A fourth and fifth defect were found by reading rather than by a failing
test, and are recorded in amendment A3: the validation loop drew its windows
from the TRAINING rng (so an early-truncated arm would have trained on
different windows than its peers), and the control arm skipped the mask
construction entirely (so the registration's claim that A0 and A1 share a
code path was not literally true, and the control's log carried no
copy-position rate). Both are fixed; the arms' code paths are now identical
and the training stream is provably independent of the evaluation schedule.

## 4b. Devices and wall-clock

- The generation read and the mechanism probe run on the **GPU** (fp32, no
  autocast). The circuit read (`eval/p5_induction.py`) is CPU-only by
  construction - it has no device switch and must stay byte-identical - and
  the five circuit reads run in **parallel**, because five sequential CPU
  reads would burn ~75 minutes of the session's wall-clock quota (Kaggle
  bills the session, not the GPU) where parallel takes ~20.
- Every checkpoint inside a comparison is read on the same device in the same
  session, and the craft baseline is re-measured there, so each comparison is
  internally consistent by construction.
- A laptop re-read of the same checkpoint is a re-measurement, not the primary
  record: CPU and GPU kernels differ, so a near-tie in the logits can in
  principle resolve differently. Any such difference is reported as such.

## 5. What is NOT in this experiment, on purpose

- **No self-generated training data.** This is now the most important omission.
  The loop lives in the model's own generation distribution, and the penalty
  only ever sees natural text, where long repeats are 1.59% of positions. A
  route that trains on the model's own looping outputs would target the
  failure directly; it needs generation at scale on the GPU and is a
  separate, separately registered experiment. The loop-pressure measurement
  says this is the route to take if the penalty fails.
- **No decoder-side changes to the model.** `model/gpt.py` is untouched. The
  trainer re-implements the forward from the same submodules and proves
  equality (`--selftest`: CE agreement 0.0, logits agreement 0.0).
- **No new seeds, no new thresholds, no re-selection.** The arms, the metric,
  the prompts and the seeds are in the prereg; the interpretations are
  pre-registered for all four outcomes of G1 x G3, and the lambda ladder was
  fixed (with its amendment) before any arm existed.
