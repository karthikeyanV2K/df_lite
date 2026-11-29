# MANIFEST - where the large artefacts are, and how to check them

The code, the preregistrations, the results and the documentation are small
and are in the git snapshot and in `df_lite_handover.zip`. The five files
below are **not** in either: they are the corpus and the model weights. They
are large, they are duplicated on this disk, and they are the only things
that need an actual copy somewhere safe.

## The canonical copies (on this disk)

| file | size | sha256 | also on Kaggle |
|---|---|---|---|
| `kaggle/out_data/pretrain_data/train.bin` | 3814.7 MB | `a57430fcd7dea76b58c0c1b464d319ed39fac3eefc810ad58f6defde92e4e2d3` | dataset `karthikeyanv2k/p6-lm44m-pretrain-data` (and the Phase-2 kernel output `karthikeyanv2k/lm44m-pretrain-data`) |
| `kaggle/out_data/pretrain_data/val.bin` | 9.5 MB | `85f414dda723777c1c7782ea442ae195c3880ed61770637897fde2b607f25170` | same dataset |
| `kaggle/out_data/pretrain_data/tokenizer.json` | 0.4 MB | `26b1f9c67e08378096c166eab1628a34c693656fd6a51816faf5413b9edbb727` | same dataset (and a copy IS in the git snapshot) |
| `kaggle/out_p4_s3_v4/dflite/runs/lm126m_craft/ckpt.pt` | 1440.4 MB | `e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729` | dataset `karthikeyanv2k/p4-craft-ckpts` |
| `kaggle/out_lm44m_s2_probe/dflite/runs/lm44m_s1/ckpt.pt` | 500.5 MB | `55b1755614509ee2fe26a7981d3a6818e9dab5b03ef8e3f970f655c1fb201516` | dataset `karthikeyanv2k/p4-craft-ckpts` (and an earlier kernel output) |

The craft checkpoint's hash is the one the P6 notebook asserts before it
trains anything, so a wrong copy stops the run instead of corrupting it.

## The P6 arm checkpoints (4 x 1.51 GB)

`kaggle/out_p6/dflite/runs/p6/{A0,A1,A2,A3}/ckpt.pt` are the four trained
P6 arms (control, lambda=16/k=8, lambda=64/k=8, lambda=64/k=16). They are
**not** on a Kaggle dataset and **not** in the git snapshot - only the
`*.pt` files are excluded, and there are no copies elsewhere. The
*evidence* (all logs, all JSONs, `generation.json`, the five circuit reads,
the copy-pressure reads, the prevalence measurement and the artefact
manifest) **is** in git, under `kaggle/out_p6/`, and is enough to re-derive
every number in `P6_RESULT.md` and `P6_ANALYSIS.md` except the weights
themselves.

> **Both P6 documents carry the P7 withdrawal banner, and nothing else
> changed.** They state P6's central verdict ("the loop and the copy are the
> same circuit at this scale") verbatim; P7 withdrew that verdict's causal
> inference. A later experiment must not silently rewrite an earlier one, so
> the correction is put **on** the documents instead: a visible banner at the
> top of each, plus a marker at the point of the claim. The mechanism is
> reversible and verified — `scripts/p6_withdrawal_banner.py --check` proves
> that `P6_RESULT.md`'s body is still **byte-identical** to what the pinned
> `scripts/p6_report.py` (sha `79744ac7…`) produces today, that
> `P6_ANALYSIS.md`'s body still matches its blessed hash in
> `runs/p6_withdrawal_manifest.json`, and that the banner's numbers are read
> from the P7 artefacts rather than typed in. The generator itself is NOT
> modified.

If the weights are needed again (e.g. to re-run the P7 self-generation
experiment from A1's checkpoint), they must be uploaded to a Kaggle dataset
first. The gate that must pass before that upload is in
`scripts/p6_push_check.py`; the same hash assertion used for the craft
checkpoint should be applied to each arm's `ckpt_sha256` as recorded in
`kaggle/out_p6/dflite/runs/p6/p5_<arm>.json`.

## The P7 experiment (no new large artefacts)

P7 **trains nothing**. It reads the canonical craft checkpoint above and
intervenes on its attention at decode time, so it adds **0 bytes** of weights
to this disk. Its outputs are all small JSON files under `runs/p7/`, and they
are in git.

## Duplicates on this disk — VERIFIED BY HASH, 2026-11-29

> **The list below was WRONG before it was measured.** It was written from
> *directory names* ("earlier session outputs containing the same
> checkpoint"), and three of the entries it named as duplicates are in fact
> **unique checkpoints with different hashes**:
> `kaggle/out_p4_s1_v3/.../probe_1gpu/ckpt.pt` (`2478e608…`),
> `kaggle/out_p4_s1_v7/.../lm126m_craft/ckpt.pt` (`9b866eda…`) and
> `kaggle/out_s1/.../lm44m_s1/ckpt.pt` (`1dd3c9ea…`). Deleting them on the
> strength of the old list would have destroyed irreplaceable artefacts.
> **A directory name is not a content hash.** The table below is the
> measured truth; re-derive it with `python runs/_verify_checkpoints.py`.

**Safe to delete — each is byte-identical to a copy that is kept:**

| file | MB | identical to |
|---|---|---|
| `kaggle/out_p4_s2_v1/dflite/runs/lm126m_craft/ckpt.pt` | 1440.4 | `kaggle/out_p4_s3_v4/…/ckpt.pt` (`e6d9fd60…`) |
| `kaggle/upload_p4_ckpts/craft_ckpt.pt` | 1440.4 | `kaggle/out_p4_s3_v4/…/ckpt.pt` (`e6d9fd60…`) |
| `kaggle/out_gen/ckpt.pt` | 500.5 | `kaggle/out_lm44m_s2_probe/…/ckpt.pt` (`55b17556…`) |
| the `out_p2_*` checkpoint groups (4 copies each of `2493fb0c…`, `253eb2a3…`, `eb80b8fe…`, `9435c172…`, `7d897c15…`, `96529a54…`, `1e74a1b2…`, `b955de66…`, `d03d69d9…`) | ~1984 | one copy of each group, in `runs/` and in `out_p2_arms` / `out_p2_seed31415` |

### What was actually reclaimed (2026-11-29), and what was NOT

> **The "9.47 GB reclaimable" figure in the first version of this list was
> WRONG, twice over, and the two mistakes are worth keeping.**

1. **`train.bin` is a HARD LINK, not a copy.** `scripts/stage_p6_corpus.py`
   stages it with `os.link`, so `kaggle/push_p6_corpus/pretrain_data/train.bin`
   and `kaggle/out_data/pretrain_data/train.bin` are **two names for the same
   bytes** (`fsutil hardlink list` shows both). Deleting one frees **0 bytes**,
   not 3,814.7 MB. **A file path is not a copy.** The same lesson as "a
   directory name is not a content hash", one level down.
2. **Some paths cannot be deleted even when a twin exists**, because a script
   names them: `scripts/hash_p3_inputs.py` hard-codes
   `kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt`, and
   `scripts/stage_p2_ckpts_dataset.py` sources the p2 checkpoints from
   `kaggle/out_p2_arms/` and `kaggle/out_p2_seed31415/`. Those were kept.

**Measured result: 34 files deleted, 5,510.6 MB (5.38 GB) genuinely freed**,
confirmed by the free-space delta (34,477.2 MB → 39,987.7 MB) and by
re-hashing every surviving file: **every deleted file's sha256 still exists
elsewhere on disk.** The manifest of what was deleted, with each file's hash
and the twin that keeps it, is `runs/disk_reclaim_manifest.json`; the tool is
`runs/_reclaim_disk.py` (dry-run by default, `--execute` to act).

**KEEP — these are the only copies, or they are the canonical ones:**

- `kaggle/out_p4_s3_v4/…/lm126m_craft/ckpt.pt` — the **canonical craft**
  checkpoint (`e6d9fd60…`). P5, P6 and P7 read this one.
- `kaggle/out_lm44m_s2_probe/…/lm44m_s1/ckpt.pt` — the **canonical base**
  checkpoint (`55b17556…`).
- `kaggle/out_s2/…/lm44m_s1/ckpt.pt` — a second copy of the base, kept
  because `scripts/hash_p3_inputs.py` names this exact path.
- `kaggle/out_p6/dflite/runs/p6/{A0,A1,A2,A3}/ckpt.pt` — the four P6 arms,
  **each the only copy of itself** (5.64 GB). They are not on Kaggle.
- `kaggle/out_p4_s1_v3/…/probe_1gpu/ckpt.pt` (`2478e608…`),
  `kaggle/out_p4_s1_v7/…/lm126m_craft/ckpt.pt` (`9b866eda…`),
  `kaggle/out_s1/…/lm44m_s1/ckpt.pt` (`1dd3c9ea…`),
  `kaggle/out_validate/…/lm44m_validate/ckpt.pt` (`1dcf77a0…`),
  and the three `observe1_xfer_*` checkpoints — **each is unique.**
- `runs/observe1_s*_12m/ckpt.pt` and `runs/p2_h*_cpt_*/ckpt.pt` — the
  canonical local copies of the nine Phase-2 checkpoints (all 9 verified
  byte-identical to `kaggle/push_p2_ckpts/manifest.json`).
- `data/observe1_*/` and `kaggle/out_*/dflite/data/observe1_*/` — the same
  tokenized corpus in `.jsonl` and packed `.npy` form, ~60 copies, ~20 GB
  total. **These are the bulk of the disk and all are regenerable from
  `train.bin` plus the tokenizer.**


## How to verify a copy

```powershell
Get-FileHash kaggle\out_p4_s3_v4\dflite\runs\lm126m_craft\ckpt.pt -Algorithm SHA256
```

or, on Linux/macOS:

```bash
sha256sum kaggle/out_p4_s3_v4/dflite/runs/lm126m_craft/ckpt.pt
```

## The disk itself

`X:\Ai\df_lite` is **23.3 GB** in total, of which roughly 20 GB is the
duplicated corpus and the repeated checkpoints. The irreplaceable part - the
code, every preregistration, every result document, the analysis outputs and
the handover documents - is about **31 MB** and is in
`df_lite_handover.zip` and in the git history.

## Copy these three things off the disk, in this order

1. `df_lite_handover.zip` (a few MB, maybe more after compression) - the
   whole project in one file.
2. `kaggle/out_p4_s3_v4/dflite/runs/lm126m_craft/ckpt.pt` (1.44 GB) - the
   trained model; without it the P6 experiment cannot run.
3. `kaggle/out_data/pretrain_data/train.bin` (3.8 GB) - the corpus; without
   it nothing can be trained at all.
