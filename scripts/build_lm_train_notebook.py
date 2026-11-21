"""
Build the 44M language-model training notebook.

Attaches the corpus kernel's output as its input, so the 2B-token corpus is
never re-downloaded or re-tokenized.

Two modes:
  validate  real 44M config, few steps — proves DDP, memory fit, and measures
            true tok/s so the full session can be planned accurately
  full      the real run

Usage:
  python scripts/build_lm_train_notebook.py --out kaggle/lm44m_validate.ipynb \
      --steps 300 --batch_size 32 --tag validate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "/kaggle/working/dflite"
DATA_KERNEL = "karthikeyanv2k/lm44m-pretrain-data"


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=32, help="per GPU")
    ap.add_argument("--tag", type=str, default="validate")
    ap.add_argument("--n_layer", type=int, default=11)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=512)
    ap.add_argument("--block_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--max_minutes", type=float, default=0.0,
                    help="clean time budget; leave 0 to run all --steps in one go")
    ap.add_argument("--resume_kernel", type=str, default=None,
                    help="kernel whose output holds ckpt.pt; its output is attached and the "
                         "checkpoint is copied into the run dir so --resume picks it up")
    args = ap.parse_args()

    run_name = f"lm44m_{args.tag}"
    nparams_note = "~43.7M with V=16384"

    cells: list[dict] = []
    cells.append(md_cell(
        f"# 44M pretraining — {args.tag}\n"
        f"\n"
        f"Attaches the corpus built by `{DATA_KERNEL}` (2B tokens, 16k BPE).\n"
        f"\n"
        f"Model: {args.n_layer}L / {args.n_embd}d / {args.n_head}h / block {args.block_size} "
        f"— {nparams_note}. RMSNorm, RoPE, SwiGLU, tied embeddings, z-loss.\n"
        f"\n"
        f"**Session options: Accelerator = GPU T4 x2, Internet = OFF.**\n"
    ))

    cells.append(code_cell(
        f"!mkdir -p {BASE}/model {BASE}/train {BASE}/runs\nprint('ready')"
    ))
    for rel in ("model/gpt.py", "train/pretrain.py"):
        cells.append(md_cell(f"Source: `{rel}`"))
        cells.append(code_cell(f"%%writefile {BASE}/{rel}\n" + (ROOT / rel).read_text(encoding="utf-8")))

    cells.append(md_cell(
        "## Locate the corpus\n"
        "\n"
        "The data kernel's output is mounted under `/kaggle/input`. This cell finds\n"
        "`train.bin` wherever it landed, so the notebook survives path changes."
    ))
    cells.append(code_cell(
        "import pathlib\n"
        "hits = sorted(pathlib.Path('/kaggle/input').rglob('train.bin'))\n"
        "assert hits, 'train.bin not found — is the corpus kernel attached as an input?'\n"
        "DATA = str(hits[0].parent)\n"
        "print('data dir:', DATA)\n"
        "for p in sorted(DATA and pathlib.Path(DATA).iterdir()):\n"
        "    print(f'  {p.name:<16} {p.stat().st_size/1e6:10.1f} MB')"
    ))

    cells.append(md_cell(
        "## Stage the corpus into RAM\n"
        "\n"
        "`/kaggle/input` is a network mount; batch gathering does 32 random small\n"
        "reads per step through it, which measured ~20k tok/s — about 10x too slow.\n"
        "Copying the 4 GB corpus to `/dev/shm` (RAM-backed) once removes that.\n"
        "\n"
        "Falls back to local disk if `/dev/shm` is too small."
    ))
    cells.append(code_cell(
        "import shutil, pathlib\n"
        "src = pathlib.Path(DATA)\n"
        "need = sum((src / f).stat().st_size for f in ('train.bin', 'val.bin'))\n"
        "shm_free = shutil.disk_usage('/dev/shm').free if pathlib.Path('/dev/shm').exists() else 0\n"
        "print(f'/dev/shm free {shm_free/1e9:.1f} GB, corpus {need/1e9:.1f} GB')\n"
        "DATA_FAST = '/dev/shm/pretrain_data' if shm_free > need * 1.2 else '/kaggle/working/pretrain_data_local'\n"
        "dst = pathlib.Path(DATA_FAST)\n"
        "if not (dst / 'train.bin').exists():\n"
        "    dst.mkdir(parents=True, exist_ok=True)\n"
        "    for f in ('train.bin', 'val.bin', 'meta.json'):\n"
        "        p = src / f\n"
        "        if p.exists():\n"
        "            print('copying', f)\n"
        "            shutil.copy(p, dst / f)\n"
        "print('fast data dir:', DATA_FAST)"
    ))

    if args.resume_kernel:
        cells.append(md_cell(
            f"## Restore the checkpoint from `{args.resume_kernel}`\n"
            "\n"
            "Leg 2 of a split run: the previous leg's output is attached as an input,\n"
            "and its `ckpt.pt` is copied into this run's directory so `--resume`\n"
            "continues the same schedule."
        ))
        cells.append(code_cell(
            "import shutil, pathlib\n"
            f"run_dir = pathlib.Path('{BASE}/runs/{run_name}')\n"
            "run_dir.mkdir(parents=True, exist_ok=True)\n"
            "hits = sorted(pathlib.Path('/kaggle/input').rglob('ckpt.pt'))\n"
            "assert hits, 'no ckpt.pt found among inputs — is the previous leg attached?'\n"
            "src_ck = hits[0]\n"
            "shutil.copy(src_ck, run_dir / 'ckpt.pt')\n"
            "print('restored', src_ck)\n"
            "print('size MB:', (run_dir / 'ckpt.pt').stat().st_size // 1_000_000)"
        ))

    cells.append(md_cell(
        "## Train\n"
        "\n"
        "Launched with `torchrun` so both T4s are used (DDP). If a single GPU is\n"
        "preferred, drop `--nproc_per_node` to 1.\n"
        "\n"
        "Checkpoints are written every `--save_every` steps; rerun this cell with\n"
        "`--resume` appended to continue after an interruption."
    ))
    cells.append(code_cell(
        "import subprocess, sys, pathlib\n"
        "cmd = [\n"
        "    sys.executable, '-m', 'torch.distributed.run', '--standalone',\n"
        "    '--nproc_per_node=2', 'train/pretrain.py',\n"
        "    '--data', DATA_FAST,\n"
        f"    '--out', 'runs/{run_name}',\n"
        f"    '--n_layer', '{args.n_layer}', '--n_head', '{args.n_head}', '--n_embd', '{args.n_embd}',\n"
        f"    '--block_size', '{args.block_size}',\n"
        f"    '--batch_size', '{args.batch_size}', '--steps', '{args.steps}',\n"
        f"    '--lr', '{args.lr}', '--warmup', '300',\n"
        f"    '--max_minutes', '{args.max_minutes}',\n"
        "    '--eval_every', '500', '--eval_batches', '10',\n"
        "    '--log_every', '50', '--save_every', '500',\n"
        "    '--device', 'cuda',\n"
        "]\n"
        + ("cmd.append('--resume')\n" if args.resume_kernel else "")
        + "print(' '.join(cmd))\n"
        "r = subprocess.run(cmd, cwd='/kaggle/working/dflite')\n"
        "print('exit code:', r.returncode)"
    ))

    cells.append(md_cell("## Result"))
    cells.append(code_cell(
        "import json, pathlib\n"
        f"p = pathlib.Path('/kaggle/working/dflite/runs/{run_name}/result.json')\n"
        "if p.exists():\n"
        "    r = json.loads(p.read_text())\n"
        "    print(json.dumps(r, indent=2))\n"
        "    tok_s = r['tokens_seen'] / (r['steps'] * 0 + 1)  # see log above for true tok/s\n"
        "else:\n"
        "    print('no result.json — run did not finish')\n"
        "for m in sorted(pathlib.Path('/kaggle/working/dflite/runs').rglob('metrics.jsonl')):\n"
        "    print()\n"
        "    print(m)\n"
        "    print(m.read_text()[-800:])"
    ))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
            "data_sources": {
                "kernels": [DATA_KERNEL] + ([args.resume_kernel] if args.resume_kernel else []),
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    # Every code cell must parse. This builder has shipped a syntax error to
    # Kaggle before; a 20-minute round trip is too expensive for that.
    import ast

    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        body = "\n".join(
            line for line in "".join(c["source"]).splitlines()
            if not line.lstrip().startswith(("!", "%"))
        )
        try:
            ast.parse(body)
        except SyntaxError as e:
            raise SystemExit(f"generated cell {i} has a syntax error: {e}\n---\n{body[:600]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB, {len(cells)} cells)")


if __name__ == "__main__":
    main()
