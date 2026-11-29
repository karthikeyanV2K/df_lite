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

If the weights are needed again (e.g. to re-run the P7 self-generation
experiment from A1's checkpoint), they must be uploaded to a Kaggle dataset
first. The gate that must pass before that upload is in
`scripts/p6_push_check.py`; the same hash assertion used for the craft
checkpoint should be applied to each arm's `ckpt_sha256` as recorded in
`kaggle/out_p6/dflite/runs/p6/p5_<arm>.json`.

## Duplicates on this disk (safe to delete, but keep the two paths above)

- `kaggle/upload_p4_ckpts/craft_ckpt.pt` - another copy of the craft
  checkpoint (same hash).
- `kaggle/out_p4_s3_v2`, `out_p4_s3_v1`, `out_p4_s1_v3`, `out_p4_s1_v7` -
  earlier session outputs containing the same checkpoint.
- `kaggle/out_s1`, `out_s2`, `out_s7`, `out_s2024`, `out_validate`,
  `out_lm44m_s2_probe` - earlier sessions containing the 44M base checkpoint.
- `data/observe1_*/` and `kaggle/out_*/dflite/data/observe1_*/` - the same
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
