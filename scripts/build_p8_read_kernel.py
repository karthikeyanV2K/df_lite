"""Build the P8/P8c READ-RECOVERY kernel.

    python scripts/build_p8_read_kernel.py --arm p8  --dataset karthikeyanv2k/p8-61k-recovered
    python scripts/build_p8_read_kernel.py --arm p8c --dataset karthikeyanv2k/p8c-61k-recovered --owner <family-user>

WHY THIS KERNEL EXISTS
----------------------
Both arms REACHED step 61,035 (P8: `ranks rc=[0, 0] wall=567.0 min`; the
trainer's final eval was 3.1904) and then BOTH died in the read phase with
`ModuleNotFoundError: No module named 'ckpt_utils'`: the launch gate checked
every command's flags but never asked whether every module the shipped
scripts import was itself shipped. train/ckpt_utils.py and eval/batchgen.py
were not, so scripts/p8_read.py could not start, the read cell raised, and
the publish cell never ran. ~9.5 GPU-h per arm sat in a kernel output
folder instead of a published dataset.

The checkpoints were recovered from the kernels' Output tabs (Kaggle saves
/kaggle/working even on an ERROR exit), sha256-verified locally, and
uploaded as the datasets named by --dataset. This kernel:

  1. mounts the recovery dataset, the p4-craft-ckpts dataset (the 45,000-
     step start), the corpus and the frozen read set;
  2. verifies EVERY sha256 before anything runs - including the recovered
     checkpoint's sha against the value measured at download time;
  3. copies the recovered checkpoint into the same run-dir layout the
     original session used, and restores the ORIGINAL rank-0 training log,
     so `rng restored: True` is parsed from the run that actually trained;
  4. runs the REGISTERED READ - the same cell strings imported from
     build_p8_kaggle_notebook, so the commands cannot drift from the
     registration;
  5. publishes under the REGISTERED step-stamped slugs
     (karthikeyanv2k/p8-craft-61k-s61035, and the control's under its own
     account).

This is not a re-run and not a new experiment: the model did its training
in the original session, and this session only performs the measurement
that registration defines at the target step - on both checkpoints, in one
session, on one device, exactly as P8_PREREG.json requires.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_p8_kaggle_notebook as B  # noqa: E402

# ---------------------------------------------------------------- the cells

SETUP_RO = """import os, pathlib, time
BASE = '__BASE__'
for d in ('model', 'train', 'data', 'eval', 'scripts', 'runs',
          'runs/__ARM__', 'runs/__ARM__/craft'):
    pathlib.Path(BASE, d).mkdir(parents=True, exist_ok=True)
STARTED_AT = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
print('READ-RECOVERY KERNEL START kernel=__KERNEL__ at', STARTED_AT)
print('this session measures a checkpoint that ALREADY reached '
      '__TARGET_STEP__; it trains nothing', flush=True)
"""

INPUT_RO = """import hashlib, json, pathlib, shutil, time
import torch
BASE = '__BASE__'
ROOT = pathlib.Path(BASE)
ROOT_IN = pathlib.Path('/kaggle/input')
TARGET = __TARGET_STEP__
CRAFT_SHA = '__CRAFT_SHA__'
TOK_SHA = '__TOK_SHA__'
RECOVERED_SHA = '__RECOVERED_SHA__'
RECOVERY_DATASET = '__RECOVERY_DATASET__'

def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

# ---- the corpus and the tokenizer (the registered bytes) ------------------
tok_hits = sorted(ROOT_IN.glob('**/__CORPUS_SLUG__/tokenizer.json'))
assert len(tok_hits) == 1, f'expected one tokenizer, got {tok_hits}'
TOK = tok_hits[0]
CORPUS = TOK.parent
train_bin = CORPUS / 'train.bin'
assert train_bin.exists() and train_bin.stat().st_size == __TRAIN_BYTES__, (
    'the corpus is wrong')
assert sha256_file(TOK) == TOK_SHA, 'the tokenizer is not the registered one'

# ---- the 45,000-step start (the old side of the registered read) ----------
old_hits = (sorted(ROOT_IN.glob('**/craft_ckpt.pt'))
            or sorted(ROOT_IN.glob('**/lm126m_craft/ckpt.pt')))
assert len(old_hits) == 1, f'expected the 45,000-step checkpoint, got {old_hits}'
CRAFT_CKPT = old_hits[0]
assert sha256_file(CRAFT_CKPT) == CRAFT_SHA, (
    'the 45,000-step checkpoint is not the registered bytes')

# ---- the RECOVERED checkpoint (the new side of the registered read) -------
new_hits = sorted(ROOT_IN.glob('**/__CKPT_PREFIX__ckpt.pt'))
assert len(new_hits) == 1, (
    f'expected the recovered __CKPT_PREFIX__ckpt.pt from '
    f'{RECOVERY_DATASET}, got {new_hits}')
RECOVERED = new_hits[0]
got_sha = sha256_file(RECOVERED)
assert got_sha == RECOVERED_SHA, (
    f'the recovered checkpoint is not the bytes that were downloaded and '
    f'verified locally: {got_sha} != {RECOVERED_SHA}')
ck = torch.load(RECOVERED, map_location='cpu', weights_only=False)
final_step = int(ck.get('step', 0))
assert final_step == TARGET, (
    f'the recovered checkpoint is at step {final_step}, not {TARGET}. '
    'This session only measures a checkpoint at the registered endpoint; '
    'it would not read an intermediate one.')
assert ((ck.get('tokenizer') or {}).get('sha256')) == TOK_SHA, (
    'the recovered checkpoint records a different tokenizer')
ck_metrics = ck.get('metrics') or []
del ck

# ---- place the recovered artefacts where the registered cells expect ------
OUT = ROOT / 'runs/__ARM__'
RUN = OUT / 'craft'
RUN.mkdir(parents=True, exist_ok=True)
shutil.copy2(RECOVERED, RUN / 'ckpt.pt')
for n in ('rng_rank0.pt', 'rng_rank1.pt'):
    rng_hits = sorted(ROOT_IN.glob(f'**/__CKPT_PREFIX__{n}'))
    assert len(rng_hits) == 1, f'expected the recovered {n}, got {rng_hits}'
    shutil.copy2(rng_hits[0], RUN / n)
# the ORIGINAL rank-0 training log travels with the checkpoint, so the
# `rng restored: True` that the summary parses is the line the TRAINING
# session printed - not something this session could have written.
for n in ('__ARM___train_rank0.log', '__ARM___train_rank1.log'):
    log_hits = sorted(ROOT_IN.glob('**/' + n))
    if len(log_hits) == 1:
        shutil.copy2(log_hits[0], ROOT / 'runs' / n)
        print('restored the original log', n, flush=True)

resume_meta = {
    'from': 'karthikeyanv2k/p4-craft-ckpts (the registered 45,000-step '
            'start of this arm)',
    'step': 45000,
    'sha256': CRAFT_SHA,
    'is_continuation': False,
    'recovered': True,
    'recovered_ckpt_sha256': RECOVERED_SHA,
    'recovered_from_kernel_output': True,
    'recovered_dataset': RECOVERY_DATASET,
}
cmd_args = __TRAIN_ARGS__
print('corpus     ', CORPUS)
print('resume ckpt', CRAFT_CKPT, CRAFT_SHA[:16], '(the registered start)')
print('recovered  ', RECOVERED, RECOVERED_SHA[:16],
      f'(step {final_step}, {len(ck_metrics)} eval points in metrics)')
print('INPUTS VERIFIED')
"""


def train_args(arm: str) -> str:
    """The command the ORIGINAL training session ran - for the record."""
    a = B.ARMS[arm]
    sched = (f"', '--lr_schedule', 'const_floor',"
             if "lr_schedule" in a["lr_schedule_args"] else "")
    return ("['--data', '<the corpus dataset>', '--out', 'runs/%s/craft', "
            "'--n_layer', '16', '--n_head', '12', '--n_embd', '768', "
            "'--block_size', '1024', '--batch_size', '8', '--accum', '2', "
            "'--steps', '61035', '--lr', '%s'%s '--warmup', '1000', "
            "'--z_loss', '1e-4', '--weight_decay', '0.1', "
            "'--grad_clip', '1.0', '--eval_every', '1000', "
            "'--eval_batches', '20', '--log_every', '50', "
            "'--save_every', '1000', '--seed', '424243', '--device', 'cuda', "
            "'--max_minutes', '600', '--resume']"
            % (arm, a["lr"], sched))


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


LOCAL_CKPT = {
    "p8": ROOT / "kaggle" / "recover_p8" / "dflite" / "runs" / "p8"
          / "craft" / "ckpt.pt",
    "p8c": ROOT / "kaggle" / "recover_p8c" / "dflite" / "runs" / "p8c"
           / "craft" / "ckpt.pt",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(B.ARMS))
    ap.add_argument("--dataset", required=True,
                    help="the recovery dataset holding the recovered "
                         "checkpoint (created from the kernel's Output tab)")
    ap.add_argument("--owner", default="",
                    help="the account that will own the kernel; empty means "
                         "the arm's default owner")
    ap.add_argument("--ckpt_sha", default="",
                    help="the sha256 of the recovered checkpoint; empty "
                         "means hash the local downloaded copy")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--bundle_dir", default="")
    args = ap.parse_args()

    arm = args.arm
    B.ARM = arm
    owner = args.owner.strip() or B.ARMS[arm]["kernel_id"].split("/")[0]
    ckpt_sha = args.ckpt_sha.strip()
    if not ckpt_sha:
        local = LOCAL_CKPT[arm]
        assert local.exists(), (
            f"{local} is missing - download the kernel's output first "
            "(kaggle kernels output) or pass --ckpt_sha")
        ckpt_sha = sha256_file(local)
        print(f"measured the recovered checkpoint's sha256 from {local}")
    print(f"recovered checkpoint sha256 {ckpt_sha}")

    out_dir = pathlib.Path(args.out_dir or f"kaggle/push_{arm}_read")
    bundle_dir = pathlib.Path(args.bundle_dir or f"kaggle/push_{arm}_read_bundle")

    readset = B.readset_manifest()
    kernel_id = f"{owner}/{arm}-read-recovery"
    subs = {
        "__BASE__": B.BASE,
        "__KERNEL__": kernel_id,
        "__ARM__": arm,
        "__TARGET_STEP__": str(B.TARGET_STEP),
        "__CRAFT_SHA__": B.CRAFT_CKPT_SHA,
        "__TOK_SHA__": B.TOK_SHA,
        "__RECOVERED_SHA__": ckpt_sha,
        "__RECOVERY_DATASET__": args.dataset,
        "__CKPT_PREFIX__": B.ARMS[arm]["ckpt_prefix"],
        "__CORPUS_SLUG__": B.CORPUS_DATASET.split("/")[-1],
        "__TRAIN_BYTES__": str(B.TRAIN_BIN_BYTES),
        "__TOKENS_PER_STEP__": str(B.TOKENS_PER_STEP),
        "__TRAIN_ARGS__": repr(train_args(arm)),
        "__SLUG_PREFIX__": B.ARMS[arm]["slug_prefix"],
        "__TITLE_PREFIX__": B.ARMS[arm]["title_prefix"],
        "__ARM_TITLE__": ("P8" if arm == "p8"
                          else "P8c (the constant-floor control arm)"),
        "__PREREG__": ("P8_PREREG.json" if arm == "p8"
                       else "P8C_PREREG.json"),
        "__VERDICT__": ("runs/_p8_verdict.py" if arm == "p8"
                        else "runs/_p8c_verdict.py"),
    }

    def sub(src: str) -> str:
        for k, v in subs.items():
            src = src.replace(k, v)
        return src

    # the read-set verification block, appended to INPUT_RO exactly as the
    # training notebook appends it to its input cell
    input_ro = sub(INPUT_RO) + (
        "\nREADSET = " + json.dumps(readset, indent=4) + "\n"
        "hits = [p for p in sorted(ROOT_IN.glob('**/test_D_len8.jsonl'))\n"
        "        if (p.parent / 'manifest.json').exists()]\n"
        "assert len(hits) == 1, f'expected one read-set dataset, got {hits}'\n"
        "RS_SRC = hits[0].parent\n"
        "ds_manifest = json.loads((RS_SRC / 'manifest.json').read_text("
        "encoding='utf-8'))\n"
        "assert set(ds_manifest['sources'].values()) == set(READSET), \\\n"
        "    'the attached p3-common dataset is not the frozen read set'\n"
        "read_root = pathlib.Path(BASE, 'data/p3_common')\n"
        "read_root.mkdir(parents=True, exist_ok=True)\n"
        "bad = []\n"
        "for rel, want in READSET.items():\n"
        "    name = rel.split('/')[0] + '.jsonl' if rel.endswith('/test.jsonl')"
        " else rel\n"
        "    srcf = RS_SRC / name\n"
        "    dst = read_root / rel\n"
        "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "    if not srcf.exists():\n"
        "        bad.append((rel, want, None))\n"
        "        continue\n"
        "    shutil.copy2(srcf, dst)\n"
        "    got = sha256_file(dst)\n"
        "    if got != want:\n"
        "        bad.append((rel, want, got))\n"
        "assert not bad, f'read set differs from the frozen bytes: {bad}'\n"
        "print('READ SET OK (17/17 sha256 identical)')\n")

    cells: list[dict] = []
    cells.append(B.md_cell(
        "# P8 read recovery - measure the checkpoint that already reached "
        "61,035\n\n"
        f"**{subs['__ARM_TITLE__']} reached step {B.TARGET_STEP:,} in its "
        "training session** (`ranks rc=[0, 0]`), but the read phase died "
        "because two imported modules were not shipped "
        "(`train/ckpt_utils.py`, `eval/batchgen.py`), so the registered read "
        "never ran and the publish cell never ran.\n\n"
        "The checkpoint was recovered from that kernel's Output tab, "
        "sha256-verified locally, and uploaded as the dataset "
        f"`{args.dataset}`. **This kernel trains nothing** - it performs the "
        "registered measurement at the registered endpoint: the harmonized "
        "val-loss estimator on BOTH checkpoints in one session (P4's "
        "instrument, the 20 fixed windows, seed 12345), the 200-window "
        "paired bootstrap, the generation read and the frozen reversal "
        "read - then publishes under the registered step-stamped slug.\n\n"
        f"Registered in `{subs['__PREREG__']}`; the verdict is computed by "
        f"`{subs['__VERDICT__']}`, not by narrative.\n"))
    cells.append(B.code_cell(sub(SETUP_RO)))
    for rel in B.ARM_SOURCES[arm]:
        cells.append(B.md_cell(f"Source: `{rel}`"))
        cells.append(B.writefile_cell(rel, rel))
    cells.append(B.md_cell("## 1. Verify every input byte"))
    cells.append(B.code_cell(input_ro))
    cells.append(B.md_cell(
        "## 2. The registered read\n\n"
        "The SAME cell the training notebook would have run, imported from "
        "the same builder so it cannot drift: both checkpoints, one "
        "session, one device, the frozen read set."))
    cells.append(B.code_cell(sub(B.READ_CELL)))
    cells.append(B.code_cell(sub(B.STATE_CELL)))
    cells.append(B.code_cell(sub(B.PUBLISH_CELL)))

    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python"},
                       "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "p8_continue.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {
        "id": kernel_id,
        "title": f"{B.ARMS[arm]['title_prefix']} read recovery",
        "code_file": "p8_continue.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "kernel_sources": [],
        "dataset_sources": [B.CORPUS_DATASET, B.CKPT_DATASET,
                            B.READSET_DATASET, args.dataset],
        "notes": ("Read recovery: the arm already reached step 61,035; "
                  "this session runs the registered read on the recovered "
                  "checkpoint and publishes under the registered slug."),
    }
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {nb_path} ({nb_path.stat().st_size / 1024:.1f} KB)")
    print(f"wrote {meta_path}")
    print(f"kernel {kernel_id}; publishes as the ambient account under "
          f"{B.ARMS[arm]['slug_prefix']}-s{B.TARGET_STEP}")
    print(f"recovered ckpt sha256 {ckpt_sha}")


if __name__ == "__main__":
    main()
