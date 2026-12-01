# P8 RUNBOOK — continue the 126M craft model to the end of the corpus

**One line:** the 126M model was trained for 45,000 steps = 1,474,560,000
tokens = **73.73%** of the 2B-token corpus, and its val-loss curve was still
descending. P8 resumes that exact checkpoint and trains it to step
**61,035** = 1,999,994,880 tokens = **99.9997%** of the corpus, then measures
whether it got better, by how much, and why.

- Cost: **~6.85 GPU-h**, **$0** cash, one free Kaggle session.
- Registered in `P8_PREREG.json` **before** any GPU time was spent.
- The verdict is computed by code (`runs/_p8_verdict.py`), never by narrative.

> **The only thing this machine cannot do is LAUNCH the run.** Measured
> 2026-12-01: every `kernels.KernelsApiService/*` route answers **401**,
> while the **datasets** api answers **200** (publish, list, files, metadata,
> download). So: *you* start the run in the Kaggle browser, and the result
> comes back over the route that works — the kernel publishes it as a
> dataset and this machine downloads it.
>
> Two consequences worth knowing before you read a failure as a credential
> problem: the legacy dataset-upload routes now answer **404** (they are
> gone, not refused), and the **quota** endpoint answers **404** too — so
> `kaggle quota` prints "Authentication required" for a route that no longer
> exists, while a dataset download with the same token works fine. A tool
> that prints a credential error is not evidence about the credential.

---

## WHAT IS ALREADY DONE (nothing for you to prepare)

| Thing | State |
|---|---|
| The registration | `P8_PREREG.json` — 9 gates, predictions, controls, machine thresholds |
| The prediction | **−0.188 nats** (2SE band 0.153–0.223), derived from the checkpoint's own curve |
| The checkpoint to resume | published as `karthikeyanv2k/p4-craft-ckpts` (sha256 `e6d9fd60…`, step 45,000, **with both per-rank RNG states**) |
| The corpus | published as `karthikeyanv2k/p6-lm44m-pretrain-data` (train.bin 4 GB = 2,000,000,000 uint16 tokens, val.bin 10 MB, tokenizer) |
| The frozen read set | published as `karthikeyanv2k/p3-common` (17 files, sha256-verified in the kernel) |
| The code | in this public repo, pinned by sha256, and the kernel verifies every byte before it trains |
| All three inputs | **PUBLIC** — so any Kaggle account with a GPU can run this, not just yours |

**No new Kaggle account. No money. No local GPU.**

---

## OPTION A — the browser path (2 cells, ~15 minutes of your time)

### Step 1 — create the notebook

1. Go to <https://www.kaggle.com/code> → **New Notebook**.
2. **Settings → Accelerator: GPU, T4 ×2.** (One T4 is not enough: the
   registered batch is 8 × accum 2 × world 2 × block 1024 = 32,768 tokens per
   step, and the run is a 2-GPU DDP job.)
3. **Settings → Internet: ON.** (Needed for the clone below and for
   publishing the result at the end.)
4. **Add Input → Datasets** → add these three, by URL if the search does not
   find them:
   - `karthikeyanv2k/p6-lm44m-pretrain-data`
   - `karthikeyanv2k/p4-craft-ckpts`
   - `karthikeyanv2k/p3-common`

### Step 2 — paste cell 1

```python
!git clone --depth 1 https://github.com/karthikeyanV2K/df_lite.git /kaggle/working/df_lite_repo
```

### Step 3 — paste cell 2

```python
%cd /kaggle/working/df_lite_repo && python kaggle/push_p8_bundle/p8_run.py
```

### Step 4 — run it

Press **Run All** (or run cell 2 after cell 1). Then **save a version** so
the output is kept.

**Wall time:** the GPU part is ~6.85 h. Add the queue wait — Kaggle's free
GPU queue has been 3–4 h. Start it when you are willing to leave the tab
open.

### Step 5 — (optional) name it

Kaggle will name the notebook something like `my-notebook`. If you want the
name in the record to be `karthikeyanv2k/p8-craft-continuation`, rename the
notebook in the browser to **P8 craft continuation** before saving a
version. (The slug is the notebook's own name; the exact slug is not part of
any gate.)

---

## OPTION B — push from the command line (needs one thing from the browser)

The kernels API answers 401 with the project's OAuth token. If you create a
**legacy API key** at <https://www.kaggle.com/settings/api> and save it as
`%USERPROFILE%\.kaggle\kaggle.json`:

```json
{"username": "karthikeyanv2k", "key": "<the key you generated>"}
```

then this works from the owner's machine:

```powershell
cd X:\Ai\df_lite
python scripts\kag.py main kernels push -p kaggle\push_p8
```

`kaggle/push_p8/` holds the full notebook (149.6 KB) and its
`kernel-metadata.json`; `--check` on the builder proves the notebook on disk
is built from the repo's current source.

> Rotating the OAuth token will **not** restore the CLI. The refusal is a
> property of the token family, not of the token's age.

---

## WHAT TO WATCH IN THE LOG (in this order)

Every line below is printed by the run. If one is missing, something is
wrong — do not wait for it.

```
P8 KERNEL START kernel=karthikeyanv2k/p8-craft-continuation at ...
INPUTS VERIFIED                      <- corpus, tokenizer, ckpt sha256
READ SET OK (17/17 sha256 identical)  <- the frozen read set
RESUMING from step 45000 via ...      <- the 45,000-step FINAL
resumed at step 45000 (rng restored: True)   <- CONTROL C2. Must be True.
+ python train/pretrain.py ... --steps 61035 ... --resume
SESSION END step=61035/61035 val_loss=... wall_min=...
P8 READ SUMMARY
  harmonized old 3.27... -> new 3.0...  improvement +0.18... nats
READ PHASE DONE
CKPT SUMMARY ... "rng_restored": true
PUBLISHED: karthikeyanv2k/p8-craft-61k
```

### If you see this, stop and read it

| In the log | What it means | What to do |
|---|---|---|
| `rng restored: False` | the data stream **restarted** — this is a different experiment | stop; report it; do not report the loss as P8's result |
| `THE CLEAN STOP FIRED BEFORE THE TARGET STEP` | the 600-minute clean stop beat the schedule (it should not) | **save a version and run a NEW version of the same notebook** — it resumes from the checkpoint it wrote. Gate G6 will report the shortfall until 61,035 is reached |
| `ranks rc=[1, 0]` or `Traceback` | a rank died | the tail of both rank logs is printed; paste it to the owner |
| `PUBLICATION DID NOT HAPPEN` | the dataset publish failed — **not** a training failure | the artefacts are still in the notebook's Output tab; see the fallback below |

---

## HOW THE RESULT COMES BACK

### Normal path (automatic)

The last cell publishes the artefacts as the **public** dataset
`karthikeyanv2k/p8-craft-61k`, containing:

| File | Size | What it is |
|---|---|---|
| `craft61k_ckpt.pt` | ~1.5 GB | **the improved model** (step 61,035) |
| `craft61k_rng_rank0.pt`, `craft61k_rng_rank1.pt` | 6.8 KB | the RNG states at the end |
| `read.json` | ~1 MB | the harmonized estimator on **both** checkpoints, the 200-window paired bootstrap, and the three decoder arms |
| `reversal_read.json` | ~100 KB | the frozen 16-cell behavioural read on both checkpoints |
| `ckpt_summary.json` | ~40 KB | the metrics trajectory (gate G7 reads it), the step, the tokenizer hash, the resume facts |
| `artefact_manifest.json`, `SESSION_STATE.json`, `README.txt` | small | provenance |

The owner's machine then pulls it with the datasets api (the route that
works):

```powershell
cd X:\Ai\df_lite
python scripts\kag.py main datasets download karthikeyanv2k/p8-craft-61k -p runs\p8
```

### Fallback path (if the publish failed)

In the notebook's **Output** tab, download `runs/p8/read.json`,
`runs/p8/reversal_read.json` and `runs/p8/ckpt_summary.json` (all small), put
them in `runs/p8/` on the owner's machine, and the verdict computer will
work. The 1.5 GB checkpoint can be downloaded from the Output tab too
("Download All" → the output zip).

---

## HOW THE VERDICT IS COMPUTED

```powershell
cd X:\Ai\df_lite
python runs\_p8_verdict.py
```

It reads the three artefacts and the thresholds from `P8_PREREG.json`'s
`machine` block, prints one table per gate, and writes
`runs/p8_verdict.json`. It **cannot** print PASS by construction: its
self-test (`runs/_p8_verdict_selftest.py`, 20 checks) proves it reports FAIL
for a run that changed nothing and FAIL for a restart bump.

| Gate | Question | Passes when |
|---|---|---|
| G0 | did the estimator drift since P4? | the old checkpoint scores within 0.02 nats of P4's 3.2787 |
| G1 | did the extra tokens help? | improvement ≥ 0.050 nats |
| G2 | by the predicted amount? | 0.100 ≤ improvement ≤ 0.300 nats |
| G3 | does it generalise off the 20 fixed windows? | the 200-window paired bootstrap CI of (new − old) has hi < 0 |
| G4 | did generation regress? | greedy copy8 ≤ old + 0.02 **and** top-k 50 copy8 ≤ 0.02 |
| G5 | did the behavioural read regress? | newline rate ≤ 1% **and** task accuracy ≥ old − 0.02 |
| G6 | was the run sound? | step == 61,035, all val losses finite, tokenizer sha right, **rng restored**, tokens == 1,999,994,880, resume sha right |
| G7 | is it tokens or the schedule? | the registered branch: NO_BUMP / MILD_BUMP / **RESTART_BUMP** |
| G8 | the capacity gap at 2.0B tokens | **NOT RUN by design** — that arm is P9. No verdict is claimed |

**G7 is the one to read carefully.** A 61,035-step cosine has not annealed at
step 45,000: the learning rate restarts at **1.496044e-04** = **2.493×** the
6.0e-05 floor and anneals back down. If the post-seam trajectory shows a
bump, the gain cannot be attributed to the extra tokens alone and the claim
**must** be withdrawn until a constant-floor control arm is run. The gate
computes that branch by code, not by eye.

---

## TIME, QUOTA AND MONEY

| | |
|---|---|
| GPU time | ~6.85 h (16,035 steps at the measured 21,270 tok/s) |
| Cash | $0 |
| Quota | the `karthikeyanv2k` account had **13.89 h** left of 30, refreshing **2026-12-05T00:00:00+00:00** — **last measured 2026-12-01, and it cannot be re-measured from this machine** (the quota endpoint now answers 404 while the datasets endpoints still answer 200 with the same token). **Check it in the browser before you start.** ~7.04 h would remain after this run. |
| Session limit | the notebook stops cleanly at 600 minutes and checkpoints; re-run a new version to continue |
| A fresh 61,035-step run from scratch | ≈ 26.2 GPU-h — **not** this experiment, and it does not fit the current quota |

---

## IF SOMETHING GOES WRONG — the rules this project follows

1. A failed run's number may appear **only** inside a row marked as a failed
   gate.
2. A tool that prints a credential error is **not** evidence about the
   credential.
3. The interpretation was registered **before** the arms ran and is computed
   by code. If a rule turns out to be ambiguous **after** the run, disclose
   it — do not quietly pick the convenient reading.
4. If G7 says `RESTART_BUMP`, the causal claim "more tokens made the model
   better" is **withdrawn in place**, in every document that carries it,
   exactly as P6's claim was withdrawn by P7.

---

## SEE ALSO

- `P8_PREREG.json` — the registration (the contract)
- `scripts/p8_read.py` — the measurement instrument (calibrated on **both**
  arms from a different session: it returns 3.533967 for the 44M base where
  P4 registered 3.5340, and 3.278685 for the 126M craft model where P4
  registered 3.2787 — a drift of 0.000015 nats, 1300× inside gate G0's
  tolerance. Used as both arms it returns exactly 0.000000 with a bootstrap
  CI of [0.000000, 0.000000]. The craft arm's pre-run baseline is
  `runs/p8/read_baseline_craft.json`: greedy copy8 0.746, loop rate 35.0%,
  temperature-1.0 copy8 0.000, top-k-50 copy8 0.000.)
- `scripts/build_p8_kaggle_notebook.py` — builds both launch paths; `--check`
  proves they match
- `runs/_p8_verdict.py` + `runs/_p8_verdict_selftest.py` — the verdict and
  its proof
- `runs/_p8_verify_prereg.py` — re-derives every registered number from the
  checkpoints (44 checks)
- `runs/_p8_validate_launch.py` — proves the launch path before you spend
  the GPU hours: every cell compiles, and every flag the kernel passes is
  accepted by the script it calls (122 checks). It has a self-test that
  proves it catches a broken cell and a bogus flag.
