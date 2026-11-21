"""
Build the Kaggle notebook that produces the 44M pretraining corpus.

This notebook is CPU-only and needs internet ON. It costs zero GPU quota.

Output (in /kaggle/working/pretrain_data):
  train.bin, val.bin   packed uint16 token ids
  tokenizer.json       the 16k BPE we trained from scratch
  meta.json            counts and config

The training notebook attaches THIS kernel's output as its input, so nothing
needs to be re-downloaded or re-tokenized in future sessions.

Usage:
  python scripts/build_pretrain_notebook.py --out kaggle/pretrain_data.ipynb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "/kaggle/working/dflite"


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="kaggle/pretrain_data.ipynb")
    args = ap.parse_args()

    cells: list[dict] = []

    cells.append(md_cell(
        "# 44M pretraining corpus — CPU only\n"
        "\n"
        "Downloads FineWeb-Edu sample-10BT shards, trains a 16k byte-level BPE\n"
        "tokenizer **from scratch**, tokenizes ~2B tokens and packs them into\n"
        "uint16 shards.\n"
        "\n"
        "**Session options: Accelerator = None, Internet = ON.**\n"
        "\n"
        "This uses no GPU quota. Expected runtime: 30–60 min.\n"
        "\n"
        "The output of this notebook becomes the input of the training notebook,\n"
        "so the corpus is built exactly once."
    ))

    cells.append(code_cell(
        f"!mkdir -p {BASE}/data /kaggle/working/pretrain_data\nprint('ready')"
    ))
    cells.append(md_cell("Source: `data/pretrain_data.py`"))
    cells.append(code_cell(
        "%%writefile " + f"{BASE}/data/pretrain_data.py\n"
        + (ROOT / "data" / "pretrain_data.py").read_text(encoding="utf-8")
    ))

    cells.append(md_cell(
        "## Build the corpus\n"
        "\n"
        "3 shards of FineWeb-Edu + 1 shard of FineWeb (~10% mix), ~2B tokens.\n"
        "Progress prints every 200k documents."
    ))
    cells.append(code_cell(
        f"!cd {BASE} && python data/pretrain_data.py \\\n"
        "    --out_dir /kaggle/working/pretrain_data \\\n"
        "    --vocab_size 16384 \\\n"
        "    --n_shards_edu 3 --n_shards_fw 1 \\\n"
        "    --max_train_tokens 2000000000 --val_tokens 5000000"
    ))

    cells.append(md_cell(
        "## Free the raw parquet\n"
        "\n"
        "The downloaded shards are ~4 GB and are no longer needed once packed.\n"
        "Deleting them keeps the notebook output well under the 20 GB limit."
    ))
    cells.append(code_cell(
        "import shutil, pathlib\n"
        "raw = pathlib.Path('/kaggle/working/pretrain_data/_raw')\n"
        "if raw.exists():\n"
        "    shutil.rmtree(raw)\n"
        "    print('removed raw shards')\n"
        "for p in sorted(pathlib.Path('/kaggle/working/pretrain_data').iterdir()):\n"
        "    print(f'{p.name:<20} {p.stat().st_size/1e6:10.1f} MB')"
    ))

    cells.append(md_cell(
        "## Summary\n"
        "\n"
        "Record these numbers — the training notebook expects them in `meta.json`.\n"
        "After this completes, use **Save Version** with *Save & Run All* so the\n"
        "output is preserved, then point the training notebook at this kernel's\n"
        "output as an input."
    ))
    cells.append(code_cell(
        "import json, pathlib\n"
        "m = json.loads(pathlib.Path('/kaggle/working/pretrain_data/meta.json').read_text())\n"
        "print(json.dumps(m, indent=2))\n"
        "tok_per_bin = m['train_tokens'] / 1e9\n"
        "print()\n"
        "print(f'{tok_per_bin:.2f}B train tokens ready for the 44M run')"
    ))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "None",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB, {len(cells)} cells)")


if __name__ == "__main__":
    main()
