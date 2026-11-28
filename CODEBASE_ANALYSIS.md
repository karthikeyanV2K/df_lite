# FULL CODEBASE ANALYSIS — df_lite

**Date:** 2026-11-28 · **Scope:** every `.py` in `model/ train/ eval/ scripts/ data/`
**Method:** static import/entry-point census, hash verification, AST closure analysis,
runtime import test of the generated Kaggle notebook, and execution of the gates.
**Status of this document:** every claim below is marked ✅ (verified by execution or
tooling), ◐ (verified by static reading, not executed), or ⚠️ (inferred — flagged).

---

## 0. THE HEADLINE

Three of the findings below are **not** theoretical. They would have cost GPU-hours or
produced a wrong answer, and one of them would have done it *after* the experiment had
already run.

| # | Finding | Blast radius | Status |
|---|---|---|---|
| **1** | The P6 Kaggle notebook was **not import-closed** — `cpt_bpe`, `ckpt_utils`, `batchgen` were missing | The generation read (G1's **primary** metric) would die with `ModuleNotFoundError` **after** 4 arms burned ~4 h of GPU quota | **FIXED** ✅ |
| **2** | `scripts/p6_push_check.py` **PASSED** on that broken notebook | The gate reported success while the thing it guards was wrong | **FIXED** ✅ |
| **3** | The `instructions` corpus has a **real train/eval leak**, and the builder's own detector missed it | Any validation metric on that shard is optimistic | **FIXED in the builder** ✅ (needs a rebuild) |

The pattern behind all three is the one this project has already paid for twice
(the digit-atom gate that flagged non-digits; the upload gate that reported success
without uploading):

> **A gate that reports success while the thing it guards is wrong is worse than no gate.**

Every gate added or repaired below now has a **negative control** that proves it can fail.

**And two more, found in the next pass** (2026-11-29), both of which would have
burned the session's quota before a single step was trained:

| # | Finding | Blast radius | Status |
|---|---|---|---|
| **4** | The declared corpus dataset **did not exist** — not on the author's account and not on any of the other three | The kernel mounts no corpus and dies on `assert tok_hits`, *after* the push and after the quota starts burning | **FIXED** ✅ |
| **5** | The craft checkpoint is named **`craft_ckpt.pt` at the dataset root**; the notebook globbed for `**/lm126m_craft/ckpt.pt` | The dataset is there and the kernel still cannot find it — the same failure with a different disguise | **FIXED** ✅ |

**And one more** (2026-11-29, later the same session), the most expensive of all:

| # | Finding | Blast radius | Status |
|---|---|---|---|
| **6** | The corpus slug the kernel declared, `karthikeyanv2k/lm44m-pretrain-data`, is a **NOTEBOOK**, not a dataset — and Kaggle reports a *slug* collision as a *title* collision | **Two 3 GB uploads spent** (≈40 min) before the real cause was found; a third would have done the same | **FIXED** ✅ — new slug + a gate that catches the namespace error |

**All six are the same mistake at six different levels.** #1 and #2 are about the
notebook's *contents*; #4, #5 and #6 are about the notebook's *inputs*; #3 is about
the data those inputs point at. In every case the check read a **report** (a metadata
field, a manifest, a hash of a file) instead of asking the **artefact** what it
actually contains.

---

## 1. DIRECTORY MAP

| Path | Files | Bytes | Nature |
|---|---:|---:|---|
| `kaggle/` | 752 | 18.4 GB | **generated** — kernel outputs + pushed notebooks |
| `runs/` | 653 | 3.9 GB | **generated** — local training/eval runs |
| `data/` | 530 | 2.2 GB | **generated** corpora + 14 hand-written `.py` |
| `scripts/` | 128 | 1.0 MB | hand-written source (117 `.py`, the analysis layer) |
| `eval/` | 34 | 358 KB | hand-written source (23 `.py`) |
| `train/` | 12 | 240 KB | hand-written source (6 `.py`) |
| `model/` | 2 | 29 KB | hand-written source (**1** `.py`: `gpt.py`) |

Total ≈ **24.3 GB** ✅. `MANIFEST.md:49` says 23.3 GB — the doc is ~1 GB stale ◐.

**Tracked git content ≈ 31 MB.** The other 24.27 GB is regenerable or already published
to Kaggle. This is the number that matters for the handover.

---

## 2. DEPENDENCY MAP

`model/gpt.py` is the true root — a leaf that imports only torch.

```
model/gpt.py ──────────► imported by 24 modules
   ▲
train/pretrain.py        → model.gpt
train/pretrain_ul.py     → model.gpt, pretrain
train/cpt_bpe.py         → model.gpt, ckpt_utils, batchgen, pretrain
train/cpt_h4.py          → model.gpt, ckpt_utils
eval/p5_induction.py     → model.gpt, train.pretrain
eval/fast_sample.py      → model.gpt, cpt_bpe
scripts/p6_eval.py       → cpt_bpe, fast_sample
scripts/loop_pressure.py → cpt_bpe, fast_sample, pretrain_ul
scripts/copy_pressure.py → model.gpt, pretrain_ul
scripts/repeat_prevalence.py → pretrain_ul
scripts/p5_single_head.py    → eval.p5_induction
```

**There is no package structure** — no `__init__.py`, no `pyproject.toml`, no
`requirements.txt`. Every module is imported as a *top-level* module by path
manipulation: **92 `sys.path.insert` sites across 55 files** ✅.

That is the root cause of Finding 1. A package resolves its own imports; a path-
manipulated tree does not. **The notebook's file list is a load-bearing contract**,
and it was not written down anywhere until today.

**Path portability ✅:** grep for `X:[\\/]Ai` across all `.py` → **no matches**.
Hardcoded absolute paths appear only in `.md` docs. (One exception, see §6.)

---

## 3. THE P6 EXECUTION GRAPH

```
scripts/build_p6_kernel.py ──writes──► kaggle/push_p6/p6_ul.ipynb + kernel-metadata.json
        │                                        │
        │                                        ▼
        │                          scripts/p6_push_check.py  ← the gate
        │                                        │
        ▼                                        ▼
  Kaggle T4 (2×) ──► cell: train/pretrain_ul.py --selftest   (G0 implementation gate)
                        │
                        ▼
              4 arms × 2000 steps:  A0(0,8) A1(16,8) A2(64,8) A3(64,16)
                        │
        ┌───────────────┼───────────────┬────────────────────┐
        ▼               ▼               ▼                    ▼
 scripts/p6_eval.py  eval/p5_induction.py  scripts/copy_pressure.py  (mechanism probe)
 (generation read)   (circuit read)       scripts/repeat_prevalence.py
        │               │               │
        └───────────────┴───────────────┴────────────────────┘
                        ▼
              scripts/p6_report.py ──► P6_RESULT.md   (G0–G5)
```

The trainer selftest runs **before** training ✅ (`build_p6_kernel.py:153-168`),
and the push gate asserts the notebook contains it ✅ (`p6_push_check.py:193-196`).

---

## 4. FINDING 1 — THE P6 NOTEBOOK WAS NOT IMPORT-CLOSED  🔴 FIXED

**Evidence (static, before the fix) ✅:**

- `scripts/build_p6_kernel.py:33-42` embedded **8** files.
- `kaggle/push_p6/p6_ul.ipynb` contained exactly those 8 `%%writefile` targets.
- `eval/fast_sample.py:46` → `from cpt_bpe import BpeCodec` — module level, unconditional.
- `scripts/p6_eval.py:55` → `from cpt_bpe import BpeCodec` — module level, unconditional.
- `train/cpt_bpe.py:67-68` → `from ckpt_utils import save_checkpoint`, `from batchgen import generate_greedy`.
- `ckpt_utils` appeared **0** times in the notebook; `batchgen` **0** times;
  `cpt_bpe` appeared **2** times, both as an *import statement*, never as a written file.

**The gate said PASS.** `scripts/p6_push_check.py` was executed on the broken notebook
and printed `P6 PUSH CHECK PASS` ✅. Its five checks were: embedded==repo, prereg pins,
arms/schedule, read flags, kernel metadata. **None of them asked whether the embedded
set could import itself.**

**Why it would have cost everything:** the notebook is not a package — it is a tree of
files written with `%%writefile`. An unembedded module cannot be imported no matter who
needs it. The failure would surface only *after* the four arms trained, in the
generation read — which is the source of **G1's primary metric** (`copy8`,
`P6_PREREG.json:132`).

**Runtime proof (not just static) ✅:**

| Tree | Result |
|---|---|
| The old 8-file tree, extracted and run | `ModuleNotFoundError: No module named 'cpt_bpe'` — **rc=1** |
| The new 11-file tree, extracted and run | **all 9 modules import**; `BpeCodec→cpt_bpe`, `generate_greedy→batchgen`, `save_checkpoint→ckpt_utils`, `copy_mask→pretrain_ul` |

### The fix

1. `scripts/build_p6_kernel.py:33-63` — `SOURCE_FILES` grew 8 → **11**:
   `train/cpt_bpe.py`, `train/ckpt_utils.py`, `eval/batchgen.py` added.
2. `scripts/p6_push_check.py` — **new check 6: the AST import-closure check.**
   It parses every embedded file, extracts its project-local imports, and fails if any
   target is not embedded. It is computed *from the notebook*, not from a hand-written
   list, so it cannot rot as the source changes.
3. `scripts/p6_push_check_selftest.py` — **new negative control**, 6 cases:
   the real notebook passes; dropping `cpt_bpe` / `ckpt_utils` / `batchgen` is caught
   **for the right reason**; a one-byte tamper is caught; a changed arm ladder is caught.
4. `P6_PREREG.json` — **amendment A5** records the packaging fix, the evidence, and the
   fact that it changes **no** threshold, metric, prompt, seed, penalty, schedule,
   arm, or interpretation rule. `before_any_arm_was_trained: true`.

**Post-fix state ✅:** `P6 PUSH CHECK PASS` and `P6 PUSH CHECK SELFTEST PASS (6 cases)`.

---

## 4b. FINDINGS 4 & 5 — THE KERNEL'S INPUTS DID NOT EXIST  🔴 FIXED

**These are the same class of failure as finding 1, one level out.** Finding 1 asked
"can the embedded set import itself?" and the answer was no. Findings 4 and 5 ask
"are the datasets the kernel mounts actually there, with the files it will look for?"
and the answer was **also no**.

### Finding 4 — the corpus dataset did not exist ✅

`karthikeyanv2k/lm44m-pretrain-data` was in the kernel metadata's `dataset_sources`.
It was **not a dataset at all** — it is the Phase-2 corpus-building **notebook**
(see §4b and finding 6 below). Listing every dataset on all four accounts found no
`lm44m` or `pretrain-data` entry on any of them, and listing the notebooks found
the slug there instead.

| account | datasets owned | `lm44m` / `pretrain-data` |
|---|---:|---|
| `karthikeyanv2k` (main) | 16 | none |
| `family-acc1` (acc1) | 3 | none |
| `karthikeyanv2k` (acc2) | 0 | none |
| `family-acc3` (acc3) | 3 | none |
| `family-acc4` (acc4) | 2 | none |

The corpus existed **only on the local disk** (`kaggle/out_data/pretrain_data/`:
train.bin 4,000,000,000 B + val.bin 10,000,000 B + tokenizer.json 465,222 B +
meta.json 299 B). It had never been staged and uploaded.

**The blast radius:** the kernel mounts no corpus and dies on
`assert tok_hits, 'corpus not mounted'` — *after* the push, *after* the session
starts, *after* the quota begins to burn. And the push gate said **PASS**, because
it checked that the **slug string** was in the metadata.

**Fixed** ✅: `scripts/stage_p6_corpus.py` stages the corpus with **hard links**
(no 4 GB copy), uploads it, and **polls until the on-Kaggle size of `train.bin`
equals the staged size**. `scripts/p6_dataset_check.py` (new, read-only) asks the
API whether each declared dataset exists and holds the required file names.
`scripts/p6_push_check.py` gained **check 5b**, which runs that gate under
`--remote` and prints the expected datasets on every run — so an offline run can
never be mistaken for a verified one.
### Finding 5 — the checkpoint is there under a different name ✅

```
karthikeyanv2k/p4-craft-ckpts:
   craft_ckpt.pt                       1,510,374,085 B
   craft_rng_rank0.pt                          6,839 B
   craft_rng_rank1.pt                          6,839 B
   manifest.json                               1,030 B
```

The notebook globbed for `**/lm126m_craft/ckpt.pt` — which matches **nothing** in
that dataset. The dataset was there, and the kernel still could not find it.

**Fixed** ✅: the glob tries `**/craft_ckpt.pt` first and keeps the old spelling as
a fallback. The checkpoint's sha256 is still asserted in-kernel, so a wrong file
still stops the session before training.

### Three Kaggle traps found while fixing these ✅

1. **`datasets create` on an existing slug returns rc=0 and does NOTHING.** The
   script asks the API first and uses `datasets version` when the slug exists.
2. **A dataset TITLE must be unique across datasets *and notebooks*.** The first
   upload said: *"The requested title 'P6 44M pretrain corpus' is already in use
   by a notebook. Please choose another title."* The **3 GB zip uploaded fine**
   and then the dataset creation was **rejected** — after the upload, before the
   dataset existed.
3. **The SLUG must be unique across datasets *and notebooks* too — and Kaggle
   reports a slug collision as a TITLE collision.** This is trap 2's real
   explanation, and it was found by *spending* trap 2: changing the title to
   `lm44m pretrain data 4GB` and uploading **3 GB again** produced the **same
   error**. `kaggle kernels list -m` then showed why:

   ```
   karthikeyanv2k/lm44m-pretrain-data,LM44M Pretrain Data,Karthikeyan_V2K,2026-11-11 22:10:42
   ```

   `lm44m-pretrain-data` is the Phase-2 corpus-building **NOTEBOOK**. No dataset
   can ever own that slug, whatever its title. The P4 craft run — the one that
   actually trained the checkpoint P6 continues from — mounted it correctly, as a
   **`kernel_source`**:

   ```json
   "kernel_sources": ["karthikeyanv2k/lm44m-pretrain-data", "karthikeyanv2k/lm44m-s2"],
   "dataset_sources": ["karthikeyanv2k/p3-common", "karthikeyanv2k/p4-craft-ckpts"]
   ```

   The P6 kernel had it in **`dataset_sources`** — the wrong namespace.
   `kaggle datasets files karthikeyanv2k/lm44m-pretrain-data` answered
   **403 Forbidden**, which is the API refusing to list a notebook as a dataset.

   **Cost of this one: two 3 GB uploads, ≈40 minutes, and a 20-minute polling
   loop that could never succeed** — because `datasets create` returns rc=0 even
   when it prints an error, so the script happily entered its verification loop
   against a dataset that was never going to exist.

**Fixed** ✅: the corpus now lives in a dataset of its own —
`karthikeyanv2k/p6-lm44m-pretrain-data`, title `P6 LM44M pretrain data` — and the
pair is **PROVEN, not assumed**: `scripts/slug_probe.py` and `scripts/slug_probe2.py`
create a **1-byte** dataset with the candidate slug+title and delete it again.
That costs seconds, and it is what should have been done before the first 3 GB
upload.

**The corpus bytes are unchanged and are the registered ones.** `train.bin`
4,000,000,000 B sha256 `a57430fcd7dea76b58c0c1b464d319ed39fac3eefc810ad58f6defde92e4e2d3`
and `val.bin` 10,000,000 B sha256 `85f414dd…` — exactly the hashes
`data/p3_input_hashes.json` pins for the Phase-2 kernel output that the craft
checkpoint was trained on. The P6 arms therefore continue from the craft model on
the same distribution, which is the whole point of the comparison.

### The gate that would have caught it ✅

Three gates now exist for this failure mode, each with a negative control:

| gate | what it checks | negative control |
|---|---|---|
| `p6_push_check.py` **check 5a** (offline) | a declared **dataset** source must not be a notebook-only slug | selftest **C7**: declaring `lm44m-pretrain-data` as a dataset source is caught |
| `p6_dataset_check.py` (live) | every declared dataset slug is compared against `kaggle kernels list` | the live run reports the notebook count and names any conflict |
| `scripts/slug_probe*.py` (live) | a candidate slug+title pair can actually create | runs against the real slug and deletes what it creates |

**Recorded as prereg amendments A6 and A7** — packaging only, no threshold,
metric, prompt, seed, penalty, schedule, arm or interpretation rule changed, and
no arm has been trained.

---

## 4c. FINDING 6 — THE CORPUS SLUG WAS A NOTEBOOK  🔴 FIXED

*(covered in detail above — the three Kaggle traps)*

The generalisable statement, because it will happen again:

> **A slug is a namespace, and Kaggle has two of them.** A dataset and a notebook
> cannot own the same slug, and when they collide Kaggle tells you about the
> **title**. Read the error as "this identifier is taken", then go and look at
> `kaggle kernels list` and `kaggle datasets list` **before** uploading anything
> large.

And the cost lesson, which is the general one:

> **Prove the cheap thing before the expensive thing.** Two 3 GB uploads and a
> 20-minute polling loop were spent because a 1-byte dataset would have answered
> the question in two seconds. Whenever a large upload is preceded by a
> *predictable* failure, probe the failure with the smallest possible payload
> first.

---

## 5. THE OTHER FINDINGS, RANKED

### 🔴 #2 — G0 can PASS without ever measuring the rate it exists to validate
`scripts/p6_report.py:193-197` — `if r is not None and not (...)`. A missing rank log
makes the copy-position-rate check a **no-op**: it cannot fail G0.
`P6_PREREG.json:126` registers G0 as requiring the rate to be within a factor of 2 of
1.59%. A G0 PASS would not demonstrate that the penalty fired on the right positions —
the exact failure A3-C1 was written to close. ◐ (read, not executed)

### 🔴 #3 — G4 can PASS on only 2 of its 3 registered criteria
`scripts/p6_report.py:261-267` — the val-loss criterion is inside an `is not None`
guard; if the baseline or control P5 JSON lacks a val loss, G4 still passes on
`copy8` + `loop_rate` alone. `P6_PREREG.json:148` registers **three**. ◐

### 🟠 #4 — The dose-response rule uses a weaker threshold than registered
`P6_PREREG.json:131` requires the G1 point estimate `≤ −0.20`;
`scripts/p6_report.py:334-335` applies only `ci_hi < 0`. A significant-but-small arm
(−0.05) appears in the dose-response list. The G1 gate itself (`:218`) enforces it
correctly. ◐

### 🟠 #5 — `resize_vocab.py` voids a base using a gate its own code calls mis-calibrated
`scripts/resize_vocab.py:204-212` documents the legacy absolute gate as
*"mis-calibrated"* and defines a corrected **effect** gate, which **is** computed at
`:230-244` — and then **discarded**: the void decision at `:262-263` uses the legacy
gate. `scripts/run_p1_bases.py:140-151` reads the same legacy field. ◐

### 🟠 #6 — Four independent re-implementations of the forward pass
`train/pretrain_ul.py:128-136`, `eval/fast_sample.py:52-124`,
`eval/p5_induction.py:99-135`, `scripts/_selftest_chunked_loss.py:25-37`.
Each *is* checked against the canonical by its own selftest — but each against its own
copy of the check, and `p5_induction.py:113-129` has no `pad_mask` support, so the
`model/gpt.py:81-97` masked path is unvalidated on the read side. ◐

### 🟠 #7 — Stale kernel metadata contradicts the registered ladder, inside a hash-pinned file
`build_p6_kernel.py:480-483` described the **pre-A4** ladder (`0/16/4/16`) while the
registered ladder is `0/16/64/64`. The check validated the metadata's *fields*, never
its prose. **Fixed** ✅ — the notes now state the A4 ladder, and A5 re-pins the file.

### 🟡 #8 — The registered primary metric has two implementations
`scripts/p6_eval.py:73/89/108` and `scripts/metric_audit.py:57/86` — two copies of
`copy8` / `max_rep_phrase`, neither cross-checked against the other.
The **copy-mask** is safe: one canonical implementation at
`train/pretrain_ul.py:82-108`, imported by both consumers ✅.
Numerical equivalence of the two metric copies is **unverified** ⚠️.

### 🟡 #9 — The repetition-penalty helper still fails silently on an axis regression
`eval/fast_sample.py:130-144` — the bug that *"silently killed three strategies of the
decoder sweep"* (`P6_PREREG.json:231`) is now guarded with
`if t < 0 or t >= out.size(-1): continue`, which **skips** rather than raises. A future
regression would again be silent. ◐

### 🟡 #10 — 39 source files are unreferenced by any artifact; no CI, no package metadata, no test runner
No `requirements.txt` / `pyproject.toml` / `pytest.ini` / CI config anywhere.
The nine `scripts/_selftest_*.py` are standalone scripts with their own `__main__`;
**nothing invokes them collectively**. `scripts/_selftest_p1_analyze.py:23` hardcodes
`C:\Users\karth\AppData\Local\Temp\opencode\p1_an_selftest` — the only absolute path in
the `.py` corpus that is not a `sys.path` derivation, and it makes the selftest
non-portable. ◐

---

## 6. INVARIANTS

### 6.1 Hash-pinned source artifacts — **all 12 valid** ✅
Merged across amendments A1–A4, checked by `scripts/p6_push_check.py`:

| File | SHA256 (live == pinned) |
|---|---|
| `train/pretrain_ul.py` | `9e462a7f…` |
| `eval/p5_induction.py` | `f226d723…` |
| `eval/fast_sample.py` | `130cc344…` |
| `scripts/p6_eval.py` | `4c86df16…` |
| `scripts/p6_report.py` | `79744ac7…` |
| `scripts/p6_report_selftest.py` | `58f751ef…` |
| `scripts/repeat_prevalence.py` | `744131c2…` |
| `scripts/copy_pressure.py` | `ba3b5342…` |
| `scripts/build_p6_kernel.py` | **A5:** `38893c82…` (was `363abd22…`) |
| `scripts/p6_push_check.py` | **A5:** `d85d32ad…` (was `7876aec7…`) |
| `scripts/loop_pressure.py` | `4bd4e2c8…` |
| `model/gpt.py` | `36ae7f4f…` |

`model/gpt.py` and `eval/p5_induction.py` **must stay unmodified** — the trainer
re-implements the forward instead of touching the canonical.

### 6.2 Hash-pinned data artifacts ✅
`train.bin` `a57430fc…` (4.0 GB) · `val.bin` `85f414dd…` ·
`tokenizer.json` `26b1f9c6…` · `meta.json` `3c904cf9…` ·
base ckpt `55b17556…` · craft ckpt `e6d9fd60…`.

**Negative invariant:** the raw-kernel tokenizer `f65cfb08…` (`decoder=None`) must
**NOT** be used on the read path (`data/p3_input_hashes.json:26-31`).

### 6.3 Architecture contracts ✅
B1 BPE encode path · **B2 checkpoints save the LIVE config**
(`train/ckpt_utils.py:84` `assert_config_matches_state`, re-checked at `:103`) ·
B4 optional attention padding mask (`model/gpt.py:81-97`) · B7 batched greedy ≡ batch-1 ·
chunked CE + z-loss ≡ full tensor (`model/gpt.py:196-214`) · tied embeddings ·
SwiGLU hidden = `int(8*n/3)` rounded to 64 · **canonical copy-mask** in
`train/pretrain_ul.py:82-108`.

### 6.4 Seed ledger ✅
424243 (train) · 12345 (harmonized eval) · 50505 (P5 sequence) · 777123 (generation) ·
987654 (bootstrap, 10 000 resamples) · 424243 (prevalence) · 20261120 (copy pressure).
Reserved/burned: 911, 5150, 2718.

### 6.5 The preregistration contract
`P6_PREREG.json:167` — *"if a gate fails it is reported as FAIL. Thresholds, metrics,
prompts, seeds, the penalty definition and the arm list are not changed after the
first arm's result.json exists."* ✅ **still intact: no arm has been trained.**
`P6_RESULT.md` does not exist; `runs/p6` does not exist.

---

## 7. TEST / GATE COVERAGE

| Gate | Covers | Status |
|---|---|---|
| `train/pretrain_ul.py --selftest` | CE + logit equality, mask hand-checks, ULT algebra | ✅ registered as G0's implementation gate |
| `eval/p5_induction.py --selftest` | circuit-read parity | ✅ |
| `eval/fast_sample.py --selftest` | token-for-token greedy equality vs `GPT.forward` | ✅ |
| `scripts/p6_push_check.py` | 6 checks incl. **import closure** | ✅ **repaired** |
| `scripts/p6_push_check_selftest.py` | **negative control for the above** | ✅ **new** |
| `scripts/p6_report_selftest.py` | 8 synthetic scenarios over all four G1×G3 conclusions | ✅ |
| `scripts/p5_analyze.py` | P5 C1–C6 | ✅ |
| `scripts/_selftest_*.py` (9) | pad-mask, chunked loss, batchgen, ckpt-save, cpt-bpe, p3-eval, p1/p2/p3 analysers | ✅ but **no runner invokes them** |

### Coverage gaps — important behaviours with **no** automated gate ◐
- The **import closure** of every generated notebook → **now closed for P6**; the
  P2/P3/P4 builders have **no push gate at all**.
- P6 G0's *"rate log missing"* path → not among the 8 scenarios.
- P6 G4's *"baseline val-loss absent"* path → not covered.
- P6 dose-response with a small-but-significant delta → not covered.
- DDP / resume / `STOP_AT` in `train/pretrain.py` → no selftest.
- DDP + wall-clock truncation in `train/pretrain_ul.py` → only a 3-step CPU smoke.
- Equivalence of the two `copy_k` implementations → no cross-check.
- `p5_induction.forward_capture` vs the `pad_mask` branch → no test.

---

## 8. DEAD / DUPLICATE CODE

**39 source files are referenced by no other artifact** ✅ — mostly manual,
human-invoked tools (notebook builders, Kaggle staging, ad-hoc peeks), not dead code.
Notable: `scripts/build_p2_kaggle_notebook.py`, `build_p4_kaggle_notebook.py`,
`build_handover_archive.py`, `kaggle_wait.py`, `show_loss.py`.

**Material duplication** ✅ — `sha256_file` ×13 · `load_rows` ×12 · `binom_ci` ×9 ·
`mcnemar` ×9 · `get_lr` ×3 · `copy_k` ×2 · `max_rep_phrase` ×2 · `distinct_n` ×2 ·
`save_checkpoint` ×2 (`train/ckpt_utils.py:66` and `train/train.py:264`).
The two **metric** copies are the consequential ones (§5 #8).

**Stale source inside `kaggle/out*`** ✅ — 33 stale copies and 101 byte-identical
copies. The 14 stale `model/gpt.py` copies are **pre-B4** (no chunked loss, no
`pad_mask`). Nine copies under `kaggle/out_p4_*` are byte-identical to canonical.

**14 stale default paths in docstrings**, all verified missing — e.g.
`eval/eval_ckpt.py:16` `runs/control_iid/ckpt.pt`. They are docstring usage examples,
so they do not break anything — but they are the only copy-pasteable instructions a
new reader has, and **every one is wrong**.

---

## 9. WHAT TO DO NEXT (in order)

1. **Push P6.** The blockers are fixed and the gates now prove the notebook can
   import **and** that its inputs exist in the right namespace:
   ```powershell
   cd X:\Ai\df_lite
   python scripts\stage_p6_corpus.py --stage
   python scripts\stage_p6_corpus.py --upload      # must print UPLOAD_VERIFY OK
   python scripts\p6_dataset_check.py              # must PASS
   python scripts\build_p6_kernel.py
   python scripts\p6_push_check.py --remote        # must PASS
   python scripts\p6_push_check_selftest.py        # must PASS (7 cases)
   python -m kaggle kernels push -p kaggle\push_p6
   ```
2. **Read the result** — `python scripts\p6_report.py --runs kaggle\out_p6\dflite\runs\p6 --out P6_RESULT.md`.
3. **Paper draft** (0 GPU-h) — `PAPER.md` now exists; P4/P5/P6a are all closed.
4. **Copy `df_lite_handover.zip` to two places** (cloud + email) and make the two
   Kaggle datasets public.
5. Only then: the 350M scaling point (2–3 weeks) or the self-generation experiment.

**Do not** spend GPU on anything else until P6 has a `P6_RESULT.md`.

---

*Generated 2026-11-28. Companion: `deltakeep/CODEBASE_ANALYSIS.md`.*
