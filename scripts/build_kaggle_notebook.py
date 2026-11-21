"""
Build a self-contained Kaggle notebook from the df_lite source files.

The notebook writes the real source files with %%writefile, generates its own
data, trains, and runs the k sweep. No dataset upload needed: create a Kaggle
notebook, enable GPU, paste/upload this file, Run All.

Usage:
  python scripts/build_kaggle_notebook.py --out kaggle/observe1_xfer.ipynb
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


def writefile_cell(dest: str, src_path: Path) -> dict:
    return code_cell(f"%%writefile {dest}\n" + src_path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="kaggle/observe1_xfer.ipynb")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    tag = f"s{args.seed}"

    cells: list[dict] = []

    cells.append(md_cell(
        "# OBSERVE-1 Arm C — does observation beat repetition?\n"
        "\n"
        "Trains a 3.2M Transformer on addition across 15 bases (2..16). Base 10 is\n"
        "**in training but capped at 1 carry**, so carry chaining is never shown for\n"
        "base 10. Chaining IS shown for the other 14 bases.\n"
        "\n"
        "At test time the model gets k base-10 demonstrations and must solve base-10\n"
        "additions requiring **3 chained carries** — the composition it never saw.\n"
        "\n"
        "Runtime: ~25 min on one T4. Everything is self-contained; no dataset upload."
    ))

    cells.append(code_cell(
        "!mkdir -p /kaggle/working/dflite/model /kaggle/working/dflite/train "
        "/kaggle/working/dflite/data /kaggle/working/dflite/eval\n"
        "print('dirs ready')"
    ))

    for dest, rel in [
        (f"{BASE}/model/gpt.py", "model/gpt.py"),
        (f"{BASE}/data/gen_observe1.py", "data/gen_observe1.py"),
        (f"{BASE}/data/prepare.py", "data/prepare.py"),
        (f"{BASE}/train/train.py", "train/train.py"),
        (f"{BASE}/eval/eval_ckpt.py", "eval/eval_ckpt.py"),
    ]:
        cells.append(md_cell(f"Source: `{rel}`"))
        cells.append(writefile_cell(dest, ROOT / rel))

    cells.append(md_cell(
        "## 1. Generate data\n"
        "\n"
        "Base 10 is capped at 1 carry during training; test queries need 3 chained carries."
    ))
    cells.append(code_cell(
        f"!cd {BASE} && python data/gen_observe1.py \\\n"
        f"    --out_dir {BASE}/data/observe1_xfer \\\n"
        "    --train_bases 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \\\n"
        "    --test_base 10 --cap_base 10 --cap_max_carries 1 --test_min_carries 3 \\\n"
        "    --n_train 200000 --n_val 5000 --n_test 5000"
    ))

    cells.append(md_cell("## 2. Pack into tensors"))
    cells.append(code_cell(
        f"!cd {BASE} && python data/prepare.py --data {BASE}/data/observe1_xfer --block_size 128"
    ))

    cells.append(md_cell(
        "## 3. Train\n"
        "\n"
        "Checkpoint every 500 steps so an interrupted session loses almost nothing.\n"
        "If the notebook dies, re-run this cell with `--resume`."
    ))
    cells.append(code_cell(
        f"!cd {BASE} && python train/train.py \\\n"
        f"    --data {BASE}/data/observe1_xfer \\\n"
        f"    --out {BASE}/runs/observe1_xfer_{tag} \\\n"
        "    --n_layer 4 --n_head 4 --n_embd 256 --block_size 128 \\\n"
        "    --batch_size 128 --steps 8000 --lr 1e-3 --warmup 300 \\\n"
        "    --eval_every 2000 --eval_limit 200 --log_every 1000 \\\n"
        f"    --save_every 500 --seed {args.seed} --device cuda\n"
        "\n"
        "# To resume after an interruption, rerun the same command with --resume appended."
    ))

    cells.append(md_cell(
        "## 4. The k sweep\n"
        "\n"
        "This is the result. The model has seen base 10 with at most 1 carry, and the\n"
        "chaining mechanism across 14 other bases. Test: 3 chained carries in base 10."
    ))
    cells.append(code_cell(
        f"!cd {BASE} && python eval/eval_ckpt.py \\\n"
        f"    --ckpt {BASE}/runs/observe1_xfer_{tag}/ckpt.pt \\\n"
        "    --splits \\\n"
        f"        {BASE}/data/observe1_xfer/test_k0 {BASE}/data/observe1_xfer/test_k1 \\\n"
        f"        {BASE}/data/observe1_xfer/test_k2 {BASE}/data/observe1_xfer/test_k3 \\\n"
        f"        {BASE}/data/observe1_xfer/test_k5 {BASE}/data/observe1_xfer/test_k8 \\\n"
        "    --limit 300 \\\n"
        f"    --out {BASE}/runs/observe1_xfer_{tag}/ksweep.json"
    ))

    cells.append(md_cell("## 5. Summary"))
    cells.append(code_cell(
        "import json, pathlib\n"
        f"p = pathlib.Path('{BASE}/runs/observe1_xfer_{tag}/result.json')\n"
        "if p.exists():\n"
        "    r = json.loads(p.read_text())\n"
        "    print(f\"in-distribution (<=1 carry): exact = {r['test_exact']:.4f}\")\n"
        "else:\n"
        "    print('no result.json — training did not finish')\n"
        "\n"
        "print()\n"
        "print('k-sweep on held-out 3-carry base-10 additions:')\n"
        "print('  k=0  -> no demos, must guess')\n"
        "print('  k=8  -> 8 demos showing chained carries')\n"
        "print()\n"
        "print('Compare with Arm A (repetition): 1 demo -> 0.000, 10 -> 0.160, 1000 -> 0.950')"
    ))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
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
