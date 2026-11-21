"""
Build the generation notebook for the trained 44M model.

Attaches the corpus (for tokenizer.json) and the training run (for ckpt.pt),
then samples completions at two temperatures: sampling for fluency, greedy for
factual probes.

Usage:
  python scripts/build_gen_notebook.py --out kaggle/lm44m_generate.ipynb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "/kaggle/working/dflite"
CORPUS_KERNEL = "karthikeyanv2k/lm44m-pretrain-data"
TRAIN_KERNEL = "karthikeyanv2k/lm44m-s2"

SAMPLE_PROMPTS = [
    "The history of the Roman Empire",
    "Machine learning is a field of",
    "Once upon a time, there was a small village",
    "def quicksort(arr):",
    "Photosynthesis is the process by which",
    "In 1969, humans landed on the Moon",
    "Recipe for chocolate cake:",
    "",
]
GREEDY_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "The three primary colors are",
]


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="kaggle/lm44m_generate.ipynb")
    args = ap.parse_args()

    cells: list[dict] = []
    cells.append(md_cell(
        "# 44M LM — first words\n"
        "\n"
        "Loads the finished checkpoint (45,000 steps, 1.48B tokens, val_loss 3.52)\n"
        "and samples completions. Two passes:\n"
        "\n"
        "- **sampled** (temperature 0.8, top-k 50) — fluency and style\n"
        "- **greedy** (temperature 0) — factual probes, where the model must commit\n"
        "\n"
        "**Session options: GPU T4 x2 (one is enough), Internet OFF.** Runtime ~5 min."
    ))
    cells.append(code_cell(
        f"!mkdir -p {BASE}/model {BASE}/eval\nprint('ready')"
    ))
    for rel in ("model/gpt.py", "eval/generate_lm.py"):
        cells.append(md_cell(f"Source: `{rel}`"))
        cells.append(code_cell(f"%%writefile {BASE}/{rel}\n" + (ROOT / rel).read_text(encoding="utf-8")))

    cells.append(md_cell(
        "## Gather checkpoint + tokenizer\n"
        "\n"
        "The checkpoint comes from the training kernel's output; the tokenizer from\n"
        "the corpus kernel. Both are copied into the working directory."
    ))
    cells.append(code_cell(
        "import shutil, pathlib\n"
        "inputs = pathlib.Path('/kaggle/input')\n"
        "ck_hits = sorted(inputs.rglob('ckpt.pt'))\n"
        "tok_hits = sorted(inputs.rglob('tokenizer.json'))\n"
        "assert ck_hits and tok_hits, 'missing ckpt.pt or tokenizer.json among inputs'\n"
        "CKPT = '/kaggle/working/ckpt.pt'\n"
        "TOK = '/kaggle/working/tokenizer.json'\n"
        "shutil.copy(ck_hits[0], CKPT)\n"
        "shutil.copy(tok_hits[0], TOK)\n"
        "print('ckpt :', ck_hits[0], f'{pathlib.Path(CKPT).stat().st_size/1e6:.0f} MB')\n"
        "print('token:', tok_hits[0])"
    ))

    def run_cell(prompts: list[str], temperature: float) -> str:
        import shlex
        quoted = " ".join(shlex.quote(p) for p in prompts)
        return (
            f"!cd {BASE} && python eval/generate_lm.py \\\n"
            "    --ckpt /kaggle/working/ckpt.pt \\\n"
            "    --tokenizer /kaggle/working/tokenizer.json \\\n"
            f"    --temperature {temperature} --top_k 50 \\\n"
            "    --max_new_tokens 120 --seed 0 \\\n"
            f"    --prompts {quoted}"
        )

    cells.append(md_cell(
        "## Sampled completions\n"
        "\n"
        "Empty prompt (`''`) means the model starts from the end-of-document token —\n"
        "its own idea of how a web page begins."
    ))
    cells.append(code_cell(run_cell(SAMPLE_PROMPTS, 0.8)))

    cells.append(md_cell(
        "## Greedy factual probes\n"
        "\n"
        "Temperature 0 forces the model to commit to its single most likely\n"
        "continuation. This is where a 44M model's real knowledge shows — and where\n"
        "its limits show too."
    ))
    cells.append(code_cell(run_cell(GREEDY_PROMPTS, 0.0)))

    cells.append(md_cell(
        "## What to look for\n"
        "\n"
        "- **Syntax** — should be near-perfect; 44M learns surface form fast\n"
        "- **Topic control** — does the completion stay on the prompt's subject?\n"
        "- **Facts** — greedy probes: right, wrong, or confidently wrong?\n"
        "- **Structure** — does `def quicksort(arr):` produce code-shaped text?\n"
        "\n"
        "The answers to these four decide what the hybrid-core stage tests."
    ))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
            "data_sources": {"kernels": [CORPUS_KERNEL, TRAIN_KERNEL]},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    import ast

    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        raw_lines = "".join(c["source"]).splitlines()
        # A cell whose first statement is a shell escape is not Python at all
        # (and its `\\`-continued lines are not parseable as Python).
        first_stmt = next((l for l in raw_lines if l.strip()), "")
        if first_stmt.lstrip().startswith(("!", "%")):
            continue
        body = "\n".join(
            line for line in raw_lines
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
