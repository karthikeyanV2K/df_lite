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

1. **Push P6.** The blocker is fixed and the gate now proves the notebook can import.
   ```
   cd X:\Ai\df_lite
   python scripts\build_p6_kernel.py
   python scripts\p6_push_check.py          # must PASS
   python scripts\p6_push_check_selftest.py # must PASS (6 cases)
   kaggle kernels push -p kaggle\push_p6
   ```
2. **Read the result** — `python scripts\p6_report.py --runs kaggle\out_p6\dflite\runs\p6 --out P6_RESULT.md`.
3. **Paper draft** (0 GPU-h) — P4/P5/P6a are all closed; the write-up costs nothing but time.
4. **Copy `df_lite_handover.zip` to two places** (cloud + email) and make the two
   Kaggle datasets public.
5. Only then: the 350M scaling point (2–3 weeks) or the self-generation experiment.

**Do not** spend GPU on anything else until P6 has a `P6_RESULT.md`.

---

*Generated 2026-11-28. Companion: `deltakeep/CODEBASE_ANALYSIS.md`.*
