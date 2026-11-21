"""Build the two self-contained Kaggle notebooks for Phase 2 (P2).

Kernel A (`p2-bases`): trains the two Kaggle-assigned 12.4M bases (seeds
27182 and 16180), screens them, and applies the REGISTERED stopping rule
using the laptop's screen for seed 31415 as the third input. It writes
`runs/p2_gate.json` and stops.

Kernel B (`p2-arms`): takes kernel A's output as an input, reads the gate
verdict, and trains the CPT arms ONLY if the gate is PASS.

The split exists so the registered stopping rule ("train all 3 bases first;
if fewer than 2 pass M0, stop before any CPT arm is trained") is honoured
literally -- see P2_PREREG.json amendment A3.

Both notebooks embed the real repo sources with %%writefile, so the Kaggle
run executes exactly the code that is version-controlled here. Nothing is
uploaded as a dataset.

Usage:
    python scripts/build_p2_kaggle_notebook.py
    python -m kaggle kernels push -p kaggle/push_p2_bases
    python -m kaggle kernels push -p kaggle/push_p2_arms
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "/kaggle/working/dflite"

SOURCES = [
    ("model/gpt.py", "model/gpt.py"),
    ("train/train.py", "train/train.py"),
    ("train/cpt_h4.py", "train/cpt_h4.py"),
    ("train/ckpt_utils.py", "train/ckpt_utils.py"),
    ("data/gen_observe1.py", "data/gen_observe1.py"),
    ("data/gen_h4.py", "data/gen_h4.py"),
    ("data/prepare.py", "data/prepare.py"),
    ("eval/batchgen.py", "eval/batchgen.py"),
    ("scripts/screen_base_k8.py", "scripts/screen_base_k8.py"),
    ("scripts/p2_kaggle_driver.py", "scripts/p2_kaggle_driver.py"),
]

DRIVER = f"{BASE}/scripts/p2_kaggle_driver.py"

# kernel C2 (the read) needs only the evaluator, the screener and the read
# driver -- it trains nothing.
READ_SOURCES = [
    ("model/gpt.py", "model/gpt.py"),
    ("eval/h4_eval.py", "eval/h4_eval.py"),
    ("eval/batchgen.py", "eval/batchgen.py"),
    ("data/gen_observe1.py", "data/gen_observe1.py"),
    ("scripts/screen_base_k8.py", "scripts/screen_base_k8.py"),
    ("scripts/p2_read_kaggle.py", "scripts/p2_read_kaggle.py"),
]


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def writefile_cell(dest: str, src_path: Path) -> dict:
    return code_cell(f"%%writefile {dest}\n" + src_path.read_text(encoding="utf-8"))


def source_cells() -> list[dict]:
    cells: list[dict] = []
    cells.append(code_cell(
        "!mkdir -p " + " ".join(
            f"{BASE}/{d}" for d in ("model", "train", "data", "eval", "scripts", "runs")
        ) + "\n"
        "import torch\n"
        "print('torch', torch.__version__, 'gpus', torch.cuda.device_count())\n"
        "for i in range(torch.cuda.device_count()):\n"
        "    print(' ', i, torch.cuda.get_device_name(i))"
    ))
    for dest, rel in SOURCES:
        cells.append(md_cell(f"Source: `{rel}`"))
        cells.append(writefile_cell(f"{BASE}/{dest}", ROOT / rel))
    return cells


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_bases() -> dict:
    cells: list[dict] = []
    cells.append(md_cell(
        "# P2 capacity test -- kernel A: 12.4M bases for seeds 27182 and 16180\n"
        "\n"
        "Phase 2 (P2_PREREG.json) asks whether the d1 rung of the composition\n"
        "ladder is capacity-bound at 12.4M parameters. Seed 31415 was trained on\n"
        "the laptop; seeds 27182 and 16180 are trained here so that each seed's\n"
        "base and its CPT arms share one device (amendment A3).\n"
        "\n"
        "This kernel only trains and screens the two bases and applies the\n"
        "registered stopping rule. It writes `runs/p2_gate.json`:\n"
        "\n"
        "- `PASS` -- at least 2 of the 3 bases pass M0 (OBSERVE-1 k=8 exact >= 0.92);\n"
        "  kernel B may then train the CPT arms.\n"
        "- `STOP` -- fewer than 2 valid bases; NO CPT arm is trained and the phase\n"
        "  is reported INCONCLUSIVE.\n"
        "\n"
        "The third base's screen (seed 31415, k8 = 1.0000) was measured on the\n"
        "laptop and is passed in below as `--screen_other 31415:1.0`. Every screen\n"
        "is recomputed on the laptop at read time, so the reported covariate is\n"
        "homogeneous."
    ))
    cells.extend(source_cells())
    cells.append(md_cell("## Train the two bases, screen them, apply the gate"))
    cells.append(code_cell(
        f"!cd {BASE} && python scripts/p2_kaggle_driver.py \\\n"
        "    --stage bases --seeds 27182 16180 --screen_other 31415:1.0 \\\n"
        "    2>&1 | tee runs/kernel_bases.log"
    ))
    cells.append(md_cell("## Gate verdict"))
    cells.append(code_cell(
        "import json, pathlib\n"
        f"gp = pathlib.Path('{BASE}/runs/p2_gate.json')\n"
        "print(gp.read_text() if gp.exists() else 'NO GATE FILE')\n"
        "print()\n"
        f"sp = pathlib.Path('{BASE}/runs/p2_screen')\n"
        "for f in sorted(sp.glob('*.json')):\n"
        "    print(f.name, f.read_text()[:200])"
    ))
    cells.append(md_cell(
        "## Clean the output tree\n"
        "\n"
        "The generated data is deterministic given the registered seeds and is\n"
        "regenerated on demand, so it is removed to keep the downloadable\n"
        "artefacts small. The checkpoints, the screens and the gate verdict stay."
    ))
    cells.append(code_cell(
        f"!rm -rf {BASE}/data && du -sh {BASE}/runs && ls -R {BASE}/runs | head -40"
    ))
    return notebook(cells)


def build_seed31415() -> dict:
    """Kernel C1: retrain seed 31415 entirely on Kaggle (amendment A4)."""
    cells: list[dict] = []
    cells.append(md_cell(
        "# P2 capacity test -- seed 31415 retrained on Kaggle (amendment A4)\n"
        "\n"
        "The user instructed that no GPU work run on the laptop. Seed 31415's\n"
        "base and h4 arm had been trained on the laptop and its h6 arm was\n"
        "killed by host memory pressure, so per amendment A4 the whole seed is\n"
        "retrained here on one T4 (the laptop artefacts are superseded and are\n"
        "never read):\n"
        "\n"
        "1. base: 12.4M, 15,000 steps, seed 31415 (registered recipe)\n"
        "2. M0 gate: this base's screen + the two Kaggle bases' screens\n"
        "   (27182: 0.922, 16180: 1.000) -- the gate must be PASS or NO arm\n"
        "   is trained (the registered stopping rule)\n"
        "3. arms: h4 (d1) and h6 (d0), 5,000 steps each\n"
        "\n"
        "Output: 3 checkpoints + screens + the gate verdict. The one-shot read\n"
        "is a SEPARATE kernel (`p2-read`) so a read crash cannot force a\n"
        "retrain."
    ))
    cells.extend(source_cells())
    cells.append(md_cell("## Train the base, apply the gate, train the arms"))
    cells.append(code_cell(
        f"!cd {BASE} && python scripts/p2_kaggle_driver.py \\\n"
        "    --stage all --seeds 31415 \\\n"
        "    --screen_other 27182:0.922 16180:1.0 \\\n"
        "    2>&1 | tee runs/kernel_seed31415.log"
    ))
    cells.append(md_cell("## Gate verdict and artefacts"))
    cells.append(code_cell(
        "import json, pathlib\n"
        f"gp = pathlib.Path('{BASE}/runs/p2_gate.json')\n"
        "print(gp.read_text() if gp.exists() else 'NO GATE FILE')\n"
        "print()\n"
        f"for p in sorted(pathlib.Path('{BASE}/runs').glob('**/ckpt.pt')):\n"
        "    print(f'{p}  {p.stat().st_size/1e6:.1f} MB')"
    ))
    cells.append(md_cell(
        "## Clean the output tree\n"
        "\n"
        "The generated data is deterministic and regenerated on demand; the\n"
        "checkpoints, screens and the gate stay."
    ))
    cells.append(code_cell(
        f"!rm -rf {BASE}/data && du -sh {BASE}/runs"
    ))
    return notebook(cells)


def build_read() -> dict:
    """Kernel C2: the ONE-SHOT read of all 9 checkpoints on one T4."""
    cells: list[dict] = []
    cells.append(md_cell(
        "# P2 capacity test -- the ONE-SHOT read of all 9 checkpoints\n"
        "\n"
        "This kernel never trains. It runs\n"
        "`scripts/p2_read_kaggle.py`, which:\n"
        "\n"
        "1. collects the 9 checkpoints and verifies EVERY sha256 against the\n"
        "   manifest in `karthikeyanv2k/p2-seed31415-ckpts` -- seeds\n"
        "   27182/16180 come from the `p2-arms` kernel output, seed 31415's\n"
        "   three from the checkpoint dataset (kernel `p2-seed-31415` v1\n"
        "   completed all of its training -- gate PASS 3/3 -- and then failed\n"
        "   in a display cell; errored kernels cannot be attached as inputs,\n"
        "   so its checkpoints were exported to the dataset with hashes);\n"
        "2. verifies the frozen read set `karthikeyanv2k/p2-common-readset`\n"
        "   file by file against its sha256 manifest (amendment A4) and\n"
        "   aborts on any mismatch;\n"
        "3. re-screens the three bases on THIS device, so the k8 covariate is\n"
        "   homogeneous with the read (A3/A4);\n"
        "4. performs the registered one-shot read: 9 checkpoints x 11 cells\n"
        "   x 500 rows, greedy, batched by exact token length, control\n"
        "   re-render seed 500, per-row vectors for the paired McNemar tests.\n"
        "\n"
        "Each checkpoint's result is written as soon as it is scored."
    ))
    cells.append(code_cell(
        "!mkdir -p " + " ".join(
            f"{BASE}/{d}" for d in ("model", "data", "eval", "scripts", "runs")
        ) + "\n"
        "import torch\n"
        "print('torch', torch.__version__, 'gpu', torch.cuda.get_device_name(0))"
    ))
    for dest, rel in READ_SOURCES:
        cells.append(md_cell(f"Source: `{rel}`"))
        cells.append(writefile_cell(f"{BASE}/{dest}", ROOT / rel))
    cells.append(md_cell("## Inputs visible to this kernel"))
    cells.append(code_cell(
        "import glob\n"
        "print('mounts:')\n"
        "for p in sorted(glob.glob('/kaggle/input/*')):\n"
        "    print(' ', p)\n"
        "print()\n"
        "print('kernel-output checkpoints (nested layout):')\n"
        "for p in sorted(glob.glob('/kaggle/input/*/**/ckpt.pt', recursive=True)):\n"
        "    print(' ', p)\n"
        "print()\n"
        "print('dataset checkpoints (flat layout):')\n"
        "for p in sorted(glob.glob('/kaggle/input/*/**/*.pt', recursive=True)):\n"
        "    print(' ', p)\n"
        "print()\n"
        "print('manifests:')\n"
        "for p in sorted(glob.glob('/kaggle/input/*/**/manifest.json', recursive=True)):\n"
        "    print(' ', p)"
    ))
    cells.append(md_cell("## Verify, re-screen, and run the one-shot read"))
    cells.append(code_cell(
        f"!cd {BASE} && python scripts/p2_read_kaggle.py \\\n"
        "    2>&1 | tee runs/kernel_read.log"
    ))
    cells.append(md_cell("## Result summary"))
    cells.append(code_cell(
        "import json, pathlib\n"
        "base = pathlib.Path('/kaggle/working/dflite/runs')\n"
        "sc = base / 'p2_screen_local.json'\n"
        "if sc.exists():\n"
        "    print('screens on the read device:', sc.read_text())\n"
        "print()\n"
        "for p in sorted((base / 'p2_eval').glob('*.json')):\n"
        "    d = json.loads(p.read_text())\n"
        "    for name, cells_ in d.items():\n"
        "        k6 = cells_.get('k6')\n"
        "        print(f\"{p.stem:20s} k6 {k6}\")"
    ))
    cells.append(md_cell(
        "## Clean the output tree\n"
        "\n"
        "The generated observe1 data is removed; the read results, the row\n"
        "vectors and the screens stay."
    ))
    cells.append(code_cell(
        f"!rm -rf {BASE}/data && du -sh {BASE}/runs"
    ))
    return notebook(cells)


def build_arms(base_src: str = "/kaggle/input/p2-bases") -> dict:
    cells: list[dict] = []
    cells.append(md_cell(
        "# P2 capacity test -- kernel B: CPT arms for seeds 27182 and 16180\n"
        "\n"
        "Kernel A (`p2-bases`) trained and screened the two Kaggle bases and\n"
        "applied the registered stopping rule. Its output is attached to this\n"
        "kernel as an input dataset, so the base checkpoints are exactly the\n"
        "ones the gate was applied to.\n"
        "\n"
        "This kernel trains the CPT arms ONLY if `runs/p2_gate.json` says PASS:\n"
        "- d1 arm: `data/h4_xfer` (<=1 carry), 5,000 steps, 75% replay\n"
        "- d0 arm: `data/h6_xfer` (natural, up to 3 carries), 5,000 steps, 75% replay\n"
        "\n"
        "If the gate says STOP, the driver exits without training anything."
    ))
    cells.extend(source_cells())
    cells.append(md_cell("## Locate the upstream base checkpoints and the gate"))
    cells.append(code_cell(
        "import glob, pathlib\n"
        "print('inputs:')\n"
        "for p in sorted(glob.glob('/kaggle/input/*')):\n"
        "    print(' ', p)\n"
        "print()\n"
        "print('gate files:')\n"
        "for p in sorted(glob.glob('/kaggle/input/*/**/p2_gate.json', recursive=True)):\n"
        "    print(' ', p)\n"
        "print()\n"
        "print('base checkpoints:')\n"
        "for p in sorted(glob.glob('/kaggle/input/*/**/ckpt.pt', recursive=True)):\n"
        "    print(' ', p)"
    ))
    cells.append(md_cell("## Train the arms"))
    cells.append(code_cell(
        f"!cd {BASE} && python scripts/p2_kaggle_driver.py \\\n"
        "    --stage arms --seeds 27182 16180 \\\n"
        "    2>&1 | tee runs/kernel_arms.log"
    ))
    cells.append(md_cell("## Summary"))
    cells.append(code_cell(
        "import json, pathlib\n"
        f"sp = pathlib.Path('{BASE}/runs')\n"
        "for f in sorted(sp.glob('p2_kaggle_summary_*.json')):\n"
        "    print('==', f.name, '==')\n"
        "    print(f.read_text())\n"
        "print()\n"
        "for p in sorted(sp.glob('**/ckpt.pt')):\n"
        "    print(f'{p}  {p.stat().st_size/1e6:.1f} MB')"
    ))
    cells.append(md_cell(
        "## Clean the output tree\n"
        "\n"
        "Remove the regenerated data; the checkpoints and summaries stay."
    ))
    cells.append(code_cell(
        f"!rm -rf {BASE}/data && du -sh {BASE}/runs"
    ))
    return notebook(cells)


def metadata(slug: str, title: str, code_file: str,
             kernel_sources: list[str] | None = None,
             dataset_sources: list[str] | None = None) -> dict:
    md = {
        "id": f"karthikeyanv2k/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "kernel_sources": kernel_sources or [],
        "notes": ("Phase 2 capacity test (P2_PREREG.json). See the notebook "
                  "markdown for the exact registered role of this kernel."),
    }
    if dataset_sources:
        # datasets attach through their own field; kernel_sources only
        # accepts kernels
        md["dataset_sources"] = dataset_sources
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="kaggle")
    ap.add_argument("--bases_ref", default="karthikeyanv2k/p2-bases",
                    help="the upstream kernel whose output kernel B attaches")
    ap.add_argument("--arms_ref", default="karthikeyanv2k/p2-arms",
                    help="the arms kernel whose output the read kernel attaches")
    ap.add_argument("--seed31415_ref", default="karthikeyanv2k/p2-seed-31415",
                    help="the seed-31415 kernel whose output the read kernel attaches")
    args = ap.parse_args()
    out_root = ROOT / args.out_dir

    dirs = {
        "bases": out_root / "push_p2_bases",
        "arms": out_root / "push_p2_arms",
        "seed31415": out_root / "push_p2_seed31415",
        "read": out_root / "push_p2_read",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    nb = build_bases()
    (dirs["bases"] / "p2_bases.ipynb").write_text(json.dumps(nb, indent=1),
                                                  encoding="utf-8")
    (dirs["bases"] / "kernel-metadata.json").write_text(
        json.dumps(metadata("p2-bases", "P2 bases", "p2_bases.ipynb"), indent=1),
        encoding="utf-8")

    nb = build_arms(base_src=f"/kaggle/input/{args.bases_ref.split('/')[-1]}")
    (dirs["arms"] / "p2_arms.ipynb").write_text(json.dumps(nb, indent=1),
                                                encoding="utf-8")
    (dirs["arms"] / "kernel-metadata.json").write_text(
        json.dumps(metadata("p2-arms", "P2 arms", "p2_arms.ipynb",
                            kernel_sources=[args.bases_ref]), indent=1),
        encoding="utf-8")

    nb = build_seed31415()
    (dirs["seed31415"] / "p2_seed31415.ipynb").write_text(
        json.dumps(nb, indent=1), encoding="utf-8")
    (dirs["seed31415"] / "kernel-metadata.json").write_text(
        json.dumps(metadata("p2-seed31415", "P2 seed 31415",
                            "p2_seed31415.ipynb"), indent=1),
        encoding="utf-8")

    nb = build_read()
    (dirs["read"] / "p2_read.ipynb").write_text(json.dumps(nb, indent=1),
                                                encoding="utf-8")
    (dirs["read"] / "kernel-metadata.json").write_text(
        json.dumps(metadata("p2-read", "P2 read", "p2_read.ipynb",
                            kernel_sources=[args.arms_ref],
                            dataset_sources=["karthikeyanv2k/p2-common-readset",
                                             "karthikeyanv2k/p2-seed31415-ckpts"]),
                   indent=1),
        encoding="utf-8")

    for name, d in dirs.items():
        nb_file = next(d.glob("*.ipynb"))
        print(f"wrote {nb_file} ({nb_file.stat().st_size / 1024:.1f} KB)  [{name}]")
    print(f"kernel B attaches to: {args.bases_ref}")
    print(f"read kernel attaches to: kernel {args.arms_ref}; datasets "
          f"karthikeyanv2k/p2-common-readset, karthikeyanv2k/p2-seed31415-ckpts")


if __name__ == "__main__":
    main()
