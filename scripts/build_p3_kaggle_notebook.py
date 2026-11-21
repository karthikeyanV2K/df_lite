"""Build the Phase-3 arm kernels: one Kaggle session per account, two arms.

Supersedes the single-session 4-arm/2-wave layout (P3_PREREG.json amendment
A3). Each session trains ONE seed's pair of curricula (d1 + d0, one arm per
T4), then reads ONLY the checkpoints it produced, with the same evaluator,
the same hash-verified read set and the same decoding settings.

Inputs, attached as kernel_sources:
    relay layout (second account, A3):
        karthikeyanv2k/lm44m-relay -> relay/pretrain_data/{tokenizer,train,val,meta}
                                      relay/base/lm44m_s1_ckpt.pt
    direct layout (main account, A4):
        karthikeyanv2k/lm44m-pretrain-data, karthikeyanv2k/lm44m-s2
    both layouts: karthikeyanv2k/p3-common (the frozen read set, A5)

The read set is SHIPPED as a dataset (A5), not regenerated: CPython 3.13
(Kaggle) and 3.14 draw different random.Random streams, so in-kernel
regeneration produced 17/17 different files. The same generator on 3.13
reproduces `data/p3_common` byte for byte, so the shipped files are the
registered bytes. All 17 hashes are verified before any training starts. The
base English covariate (M0) is measured from the base checkpoint with the same
fixed windows the trainer uses (seed 12345, 20 batches).

Usage:
    python scripts/build_p3_kaggle_notebook.py --owner main \
        --kernel_id karthikeyanv2k/p3-arms-main --arms d1:777001,d0:777001 \
        --read-base --out_dir kaggle/push_p3_main

    python scripts/build_p3_kaggle_notebook.py --owner acc1 \
        --kernel_id family-acc1/p3-arms-acc1 --arms d1:777002,d0:777002 \
        --r0 --out_dir kaggle/push_p3_acc1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "/kaggle/working/dflite"

SOURCES = [
    ("model/gpt.py", "model/gpt.py"),
    ("train/cpt_bpe.py", "train/cpt_bpe.py"),
    ("train/ckpt_utils.py", "train/ckpt_utils.py"),
    ("train/pretrain.py", "train/pretrain.py"),
    ("eval/batchgen.py", "eval/batchgen.py"),
    ("eval/p3_eval.py", "eval/p3_eval.py"),
    ("data/gen_p3_reverse.py", "data/gen_p3_reverse.py"),
]

TOKENIZER_SHA = hashlib.sha256(
    (ROOT / "kaggle/out_data/pretrain_data/tokenizer.json").read_bytes()).hexdigest()


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": src.splitlines(keepends=True)}


def writefile_cell(dest: str, src_path: Path) -> dict:
    return code_cell(f"%%writefile {dest}\n" + src_path.read_text(encoding="utf-8"))


def readset_manifest() -> dict[str, str]:
    src = ROOT / "data/p3_common"
    out: dict[str, str] = {}
    for p in sorted(src.rglob("*")):
        if p.is_file():
            out[p.relative_to(src).as_posix()] = hashlib.sha256(
                p.read_bytes()).hexdigest()
    if len(out) != 17:
        raise SystemExit(f"expected 17 read-set files, got {len(out)}")
    return out


def build(owner: str, arms: list[tuple[str, str]], read_base: bool,
          r0: bool, layout: str = "relay") -> dict:
    cells: list[dict] = []
    arm_specs = ", ".join(f"{c}@{s}" for c, s in arms)
    cells.append(md_cell(
        f"# Phase 3 arms — {owner}\n"
        "\n"
        f"Arms: `{arm_specs}` (one per GPU).\n"
        "\n"
        "5,000 steps, 32,768 supervised tokens/step, 75% FineWeb replay,\n"
        "lr 1e-4 cosine, warmup 100, z_loss 1e-4. Inputs come from the public\n"
        f"{layout} inputs (A3/A4); the read set is the shipped dataset\n"
        "`karthikeyanv2k/p3-common` (A5) and every file is hash-checked before\n"
        "training starts. The read happens once, in this session, after both\n"
        "arms finish.\n"
    ))
    cells.append(code_cell(
        "!mkdir -p " + " ".join(
            f"{BASE}/{d}" for d in ("model", "train", "data", "eval", "runs",
                                    "runs/p3_eval")
        ) + "\n"
        "import os, torch\n"
        "print('PHASE3 KERNEL START owner=" + owner + " arms=" + arm_specs + "')\n"
        "print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),\n"
        "      'gpus', torch.cuda.device_count())\n"
        "for i in range(torch.cuda.device_count()):\n"
        "    print('  gpu', i, torch.cuda.get_device_name(i))\n"
        "assert torch.cuda.is_available(), 'no GPU: this kernel needs one'\n"
        "print('CUDA_VISIBLE_DEVICES=', os.environ.get('CUDA_VISIBLE_DEVICES'))"
    ))
    for dest, rel in SOURCES:
        cells.append(md_cell(f"Source: `{rel}`"))
        cells.append(writefile_cell(f"{BASE}/{dest}", ROOT / rel))

    cells.append(md_cell(
        "## 1. Discover + verify the input (A3)\n"
        "\n"
        f"Layout: `{layout}`. The corpus and the 44M base are read FROM THE\n"
        "MOUNT (no 3.8 GB copy). The tokenizer sha256 must equal the\n"
        "registered one."
    ))
    if layout == "relay":
        tok_glob = "'**/relay/pretrain_data/tokenizer.json'"
        ck_glob = "'**/relay/base/lm44m_s1_ckpt.pt'"
        tok_label, ck_label = "relay tokenizer", "relay base ckpt"
    else:
        tok_glob = "'**/pretrain_data/tokenizer.json'"
        ck_glob = "'**/lm44m_s1/ckpt.pt'"
        tok_label, ck_label = "private corpus tokenizer", "private base ckpt"
    pinned = json.loads((ROOT / "data/p3_input_hashes.json").read_text(encoding="utf-8"))
    cells.append(code_cell(
        "import glob, hashlib, json, pathlib, shutil, time\n"
        "root = pathlib.Path('/kaggle/input')\n"
        "print('mounts:')\n"
        "for p in sorted(root.iterdir()):\n"
        "    print(' ', p)\n"
        "\n"
        f"tok_hits = sorted(root.glob({tok_glob}))\n"
        f"ck_hits = sorted(root.glob({ck_glob}))\n"
        f"print('{tok_label}:', tok_hits)\n"
        f"print('{ck_label}:', ck_hits)\n"
        "assert len(tok_hits) == 1, f'expected exactly ONE tokenizer, got {tok_hits}'\n"
        "assert len(ck_hits) == 1, f'expected exactly ONE base ckpt, got {ck_hits}'\n"
        "CORPUS = tok_hits[0].parent\n"
        "BASE_CKPT = ck_hits[0]\n"
        "\n"
        "def sha256_file(path, chunk=8 << 20):\n"
        "    h = hashlib.sha256()\n"
        "    with pathlib.Path(path).open('rb') as f:\n"
        "        for block in iter(lambda: f.read(chunk), b''):\n"
        "            h.update(block)\n"
        "    return h.hexdigest()\n"
        "\n"
        "# The Phase-2 kernel wrote the tokenizer with decoder=None, which makes\n"
        "# tokenizers.decode() join tokens with spaces and would score every read\n"
        "# at ~0. The registered tokenizer is the same vocab/merges with an empty\n"
        "# Sequence decoder; scripts/fix_tokenizer_decode.py is the sanctioned\n"
        "# repair, and this transform reproduces the registered file byte for byte\n"
        "# (checked below against the pinned sha256).\n"
        f"TOK = pathlib.Path('{BASE}/pretrain_data/tokenizer.json')\n"
        "TOK.parent.mkdir(parents=True, exist_ok=True)\n"
        "raw = json.loads((CORPUS / 'tokenizer.json').read_text(encoding='utf-8'))\n"
        "raw['decoder'] = {'type': 'Sequence', 'decoders': []}\n"
        "TOK.write_text(json.dumps(raw, ensure_ascii=False), encoding='utf-8')\n"
        "print('tokenizer repaired ->', TOK, TOK.stat().st_size, 'bytes')\n"
        "\n"
        "PINNED = " + json.dumps(pinned["files"], indent=4) + "\n"
        "PATHS = {\n"
        "    'pretrain_data/tokenizer.json': TOK,\n"
        "    'pretrain_data/train.bin': CORPUS / 'train.bin',\n"
        "    'pretrain_data/val.bin': CORPUS / 'val.bin',\n"
        "    'pretrain_data/meta.json': CORPUS / 'meta.json',\n"
        "    'base/lm44m_s1_ckpt.pt': BASE_CKPT,\n"
        "}\n"
        "t0 = time.time()\n"
        "for rel, spec in PINNED.items():\n"
        "    p = PATHS[rel]\n"
        "    n = p.stat().st_size\n"
        "    got = sha256_file(p)\n"
        "    ok = (n == spec['bytes']) and (got == spec['sha256'])\n"
        "    print(f'  {rel:28s} {n:>13,d}  {got[:16]}...  {\"OK\" if ok else \"MISMATCH\"}',\n"
        "          flush=True)\n"
        "    assert ok, f'{rel} is not the registered input'\n"
        "tok_sha = PINNED['pretrain_data/tokenizer.json']['sha256']\n"
        "print(f'INPUT OK ({len(PINNED)} files, {time.time() - t0:.0f}s)')"
    ))

    cells.append(md_cell("## 2. Generate the CPT curricula (registered seeds)"))
    cells.append(code_cell(
        f"!cd {BASE} && python data/gen_p3_reverse.py --mode train "
        "--out_dir data/p3_d1 --lengths 2,3,4,5,6,7 --n_train 50000 "
        "--n_val 2000 --seed 777011\n"
        f"!cd {BASE} && python data/gen_p3_reverse.py --mode train "
        "--out_dir data/p3_d0 --lengths 2,3,4,5,6,7,8 --n_train 50000 "
        "--n_val 2000 --seed 777012"
    ))

    manifest = readset_manifest()
    cells.append(md_cell(
        "## 3. Materialise the frozen read set and verify it byte for byte (A5)\n"
        "\n"
        "The read set is SHIPPED as `karthikeyanv2k/p3-common`, not regenerated:\n"
        "the generator is deterministic per interpreter but CPython 3.13 (Kaggle)\n"
        "and 3.14 draw different `random.Random` streams, so in-kernel regeneration\n"
        "produced 17/17 different files. Running the same generator on 3.13\n"
        "reproduces `data/p3_common` byte for byte, so the shipped files ARE the\n"
        "registered bytes. Nothing is trained unless all 17 hashes match."
    ))
    cells.append(code_cell(
        "READSET = " + json.dumps(manifest, indent=4) + "\n"
        "hits = sorted(root.glob('**/test_D_len8.jsonl'))\n"
        "print('read-set mounts:', hits)\n"
        "assert len(hits) == 1, f'expected exactly one read-set dataset, got {hits}'\n"
        "RS_SRC = hits[0].parent\n"
        "print('read-set dir:', RS_SRC)\n"
        "ds_manifest = json.loads((RS_SRC / 'manifest.json').read_text(encoding='utf-8'))\n"
        "assert set(ds_manifest['sources'].values()) == set(READSET), \\\n"
        "    'the attached dataset is not this read set'\n"
        "\n"
        "def flat_name(rel):\n"
        "    return rel.split('/')[0] + '.jsonl' if rel.endswith('/test.jsonl') else rel\n"
        "\n"
        f"read_root = pathlib.Path('{BASE}/data/p3_common')\n"
        "read_root.mkdir(parents=True, exist_ok=True)\n"
        "bad = []\n"
        "for rel, want in READSET.items():\n"
        "    src = RS_SRC / flat_name(rel)\n"
        "    dst = read_root / rel\n"
        "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "    if not src.exists():\n"
        "        bad.append((rel, want, None))\n"
        "        continue\n"
        "    shutil.copy2(src, dst)\n"
        "    got = sha256_file(dst)\n"
        "    if got != want:\n"
        "        bad.append((rel, want, got))\n"
        "print('read-set files', len(READSET), 'verified')\n"
        "for rel, want, got in bad:\n"
        "    print('MISMATCH', rel, want[:16], '!=', (got or 'MISSING')[:16])\n"
        "assert not bad, 'read set differs from the frozen bytes'\n"
        "print('READ SET OK (17/17 sha256 identical)')"
    ))

    cells.append(md_cell(
        "## 4. Base English covariate (M0)\n"
        "\n"
        "Same function, same val.bin windows, same seed the trainer uses\n"
        "(20 batches, seed 12345), measured from the base checkpoint itself."
    ))
    cells.append(code_cell(
        "import sys, json, torch\n"
        f"sys.path.insert(0, '{BASE}')\n"
        "from train.pretrain import PackedCorpus\n"
        "from train.cpt_bpe import english_val_loss\n"
        "from model.gpt import GPT, GPTConfig\n"
        "\n"
        "ck = torch.load(BASE_CKPT, map_location='cpu', weights_only=False)\n"
        "cfg = GPTConfig(**ck['config'])\n"
        "base_model = GPT(cfg).to('cuda')\n"
        "base_model.load_state_dict(ck['model'])\n"
        "base_model.eval()\n"
        "val_corpus = PackedCorpus(CORPUS / 'val.bin', cfg.block_size)\n"
        "base_eng = english_val_loss(base_model, val_corpus, 'cuda', 20, seed=12345)\n"
        "print(f'BASE ENGLISH VAL LOSS {base_eng:.6f} (step {ck.get(\"step\")})')\n"
        "del base_model\n"
        "torch.cuda.empty_cache()\n"
        f"pathlib.Path('{BASE}/runs/base_english.json').write_text(json.dumps({{\n"
        "    'base_ckpt': str(BASE_CKPT), 'step': ck.get('step'),\n"
        "    'english_val_loss': base_eng, 'val_batches': 20, 'seed': 12345,\n"
        "    'val_bin': str(CORPUS / 'val.bin')}, indent=2), encoding='utf-8')\n"
        "print('wrote runs/base_english.json')"
    ))

    cells.append(md_cell(
        "## 5. Train the arms (one per GPU; sequential if only one is visible)"
    ))
    cells.append(code_cell(
        "import subprocess, sys, os, time, pathlib\n"
        f"ROOT = pathlib.Path('{BASE}')\n"
        "ARMS = [\n"
        + "".join(f"    ('{c}', '{s}'),\n" for c, s in arms)
        + "]\n"
        "def run_wave(pairs, gpus):\n"
        "    procs = []\n"
        "    for (c, s), gpu in zip(pairs, gpus):\n"
        "        env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = gpu\n"
        "        cmd = [sys.executable, 'train/cpt_bpe.py',\n"
        "               '--ckpt', str(BASE_CKPT),\n"
        "               '--tokenizer', str(TOK),\n"
        "               '--task', f'data/p3_{c}',\n"
        "               '--replay', str(CORPUS),\n"
        "               '--steps', '5000', '--batch_size', '32768',\n"
        "               '--lr', '1e-4', '--warmup', '100',\n"
        "               '--replay_frac', '0.75', '--replay_frac_mode', 'tokens',\n"
        "               '--z_loss', '-1',\n"
        "               '--eval_every', '500', '--eval_limit', '200',\n"
        "               '--val_batches', '20', '--log_every', '25',\n"
        "               '--save_every', '0', '--seed', s, '--device', 'cuda',\n"
        "               '--out', f'runs/p3_{c}_cpt_s{s}']\n"
        "        log = ROOT / 'runs' / f'p3_{c}_s{s}.log'\n"
        "        log.parent.mkdir(parents=True, exist_ok=True)\n"
        "        print('+', ' '.join(cmd), flush=True)\n"
        "        f = log.open('a', encoding='utf-8')\n"
        "        f.write('\\n+ ' + ' '.join(cmd) + '\\n'); f.flush()\n"
        "        procs.append((subprocess.Popen(cmd, cwd=ROOT, stdout=f,\n"
        "                                       stderr=subprocess.STDOUT, env=env), f, c, s))\n"
        "    for p, f, c, s in procs:\n"
        "        rc = p.wait(); f.close()\n"
        "        print(f'  -> {c} seed {s}: rc={rc}', flush=True)\n"
        "        if rc != 0:\n"
        "            raise SystemExit(f'arm {c} seed {s} failed with rc={rc}')\n"
        "\n"
        "gpus = [str(i) for i in range(torch.cuda.device_count())] or ['0']\n"
        "print('visible gpus', gpus, flush=True)\n"
        "if len(gpus) < len(ARMS):\n"
        "    print(f'WARNING: {len(gpus)} GPU(s) for {len(ARMS)} arms -> running '\n"
        "          'sequentially in this session (same arms, longer wall time)', flush=True)\n"
        "for i in range(0, len(ARMS), len(gpus)):\n"
        "    run_wave(ARMS[i:i + len(gpus)], gpus)\n"
        "print('ALL ARMS DONE')"
    ))

    cells.append(md_cell(
        "## 5b. Run metadata (provenance of this session)\n"
        "\n"
        "Recorded so the two sessions' read paths can be compared after the\n"
        "fact: GPU names, torch/python versions, the tokenizer hash, the relay\n"
        "paths and the read-set verification result."
    ))
    cells.append(code_cell(
        "import platform, json\n"
        "run_meta = {\n"
        f"    'owner': '{owner}',\n"
        f"    'input_layout': '{layout}',\n"
        "    'inputs_sha256_verified': len(PINNED),\n"
        "    'arms': [" + ", ".join(f"('{c}', '{s}')" for c, s in arms) + "],\n"
        "    'gpu_names': [torch.cuda.get_device_name(i)\n"
        "                  for i in range(torch.cuda.device_count())],\n"
        "    'torch': torch.__version__,\n"
        "    'python': platform.python_version(),\n"
        "    'tokenizer_sha256': tok_sha,\n"
        "    'relay_corpus': str(CORPUS),\n"
        "    'relay_base': str(BASE_CKPT),\n"
        "    'base_ckpt_bytes': BASE_CKPT.stat().st_size,\n"
        "    'base_step': ck.get('step'),\n"
        "    'base_english_val_loss': base_eng,\n"
        "    'read_set_files_verified': 17,\n"
        "    'read_limit': 500, 'read_batch_size': 16, 'read_max_new': 40,\n"
        "    'seeds': {'cpt': [s for _, s in ARMS], 'data_d1': 777011,\n"
        "              'data_d0': 777012, 'read_rows': 20261203,\n"
        "              'control_rows': 777099},\n"
        "}\n"
        f"pathlib.Path('{BASE}/runs/run_meta.json').write_text(\n"
        "    json.dumps(run_meta, indent=2), encoding='utf-8')\n"
        "print(json.dumps(run_meta, indent=2))"
    ))

    read_specs = [f"'{c}_s{s}=runs/p3_{c}_cpt_s{s}/ckpt.pt'" for c, s in arms]
    if read_base:
        read_specs.insert(0, "f'base={BASE_CKPT}'")
    cells.append(md_cell(
        "## 6. The one read (same evaluator, same rows, same decoding)\n"
        "\n"
        "Greedy, batch 16, max_new 40, the first 500 rows of each of the 16\n"
        "cells in cell order. One read per checkpoint; nothing is retrained\n"
        "after this cell."
    ))
    cells.append(code_cell(
        "specs = [" + ",\n         ".join(read_specs) + "]\n"
        "resolved = []\n"
        "for spec in specs:\n"
        "    name, _, path = spec.partition('=')\n"
        "    p = pathlib.Path(path)\n"
        "    if not p.is_absolute():\n"
        "        p = ROOT / p\n"
        "    assert p.exists(), p\n"
        "    resolved.append(f'{name}={p}')\n"
        "print('checkpoints to read:')\n"
        "for s in resolved:\n"
        "    print('  ', s)\n"
        "cmd = [sys.executable, 'eval/p3_eval.py', '--ckpts', *resolved,\n"
        "       '--data', 'data/p3_common', '--tokenizer', str(TOK),\n"
        "       '--limit', '500', '--batch_size', '16', '--max_new', '40',\n"
        "       '--device', 'cuda', '--out', 'runs/p3_eval/" + owner + ".json']\n"
        "print('+', ' '.join(cmd), flush=True)\n"
        "rc = subprocess.call(cmd, cwd=ROOT)\n"
        "print('eval rc', rc)\n"
        "assert rc == 0, 'the read failed'"
    ))

    if r0:
        cells.append(md_cell(
            "## 6b. R0 — session-homogeneity control (A3)\n"
            "\n"
            "Read the BASE checkpoint on the first 100 rows of each cell. These\n"
            "1,600 predictions never enter a registered number: they are compared\n"
            "row-for-row with the main session's base read."
        ))
        cells.append(code_cell(
            "cmd = [sys.executable, 'eval/p3_eval.py', '--ckpts', 'base=' + str(BASE_CKPT),\n"
            "       '--data', 'data/p3_common', '--tokenizer', str(TOK),\n"
            "       '--limit', '100', '--batch_size', '16', '--max_new', '40',\n"
            "       '--device', 'cuda', '--out', 'runs/p3_eval/base_r0.json']\n"
            "print('+', ' '.join(cmd), flush=True)\n"
            "rc = subprocess.call(cmd, cwd=ROOT)\n"
            "print('R0 rc', rc)\n"
            "assert rc == 0, 'R0 failed'"
        ))

    cells.append(md_cell("## 7. Summary"))
    cells.append(code_cell(
        "import json, pathlib\n"
        f"for p in sorted(pathlib.Path('{BASE}/runs/p3_eval').glob('*.json')):\n"
        "    d = json.loads(p.read_text())\n"
        "    print(f'== {p.name} ==')\n"
        "    for model, m in d['models'].items():\n"
        "        row = {c: round(r['exact'], 3) for c, r in m['results'].items()}\n"
        "        print(' ', model, row)\n"
        "\n"
        f"for p in sorted(pathlib.Path('{BASE}/runs').glob('**/metrics.json')):\n"
        "    rows = json.loads(p.read_text())\n"
        "    print(p.parent.name, 'last:', rows[-1] if rows else None)\n"
        "\n"
        "# provenance: sha256 of every artefact this session publishes\n"
        f"art = {{}}\n"
        f"for p in sorted(pathlib.Path('{BASE}/runs').rglob('*')):\n"
        "    if p.is_file() and p.suffix in ('.pt', '.json', '.log'):\n"
        f"        art[str(p.relative_to('{BASE}'))] = {{\n"
        "            'bytes': p.stat().st_size, 'sha256': sha256_file(p)}\n"
        f"pathlib.Path('{BASE}/runs/artefact_manifest.json').write_text(\n"
        "    json.dumps({'files': art}, indent=2), encoding='utf-8')\n"
        "for k, v in art.items():\n"
        "    print(f'  {k:46s} {v[\"bytes\"]:>12,d}  {v[\"sha256\"][:16]}...')\n"
        "print('PHASE3 KERNEL COMPLETE')"
    ))
    cells.append(md_cell(
        "## 8. Clean generated data (inputs stay on the mount)\n"
        "\n"
        "The curricula and the read set are reproducible from source + seeds, so\n"
        "they are not kept as outputs. Checkpoints, metrics and eval JSONs stay."
    ))
    cells.append(code_cell(
        f"!rm -rf {BASE}/data/p3_d1 {BASE}/data/p3_d0 {BASE}/data/p3_common\n"
        f"!du -sh {BASE}/runs {BASE}/runs/p3_eval"
    ))

    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3",
                                        "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True)
    ap.add_argument("--kernel_id", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--arms", required=True,
                    help="curriculum:seed, e.g. d1:777001,d0:777001")
    ap.add_argument("--read-base", action="store_true",
                    help="include the base (d2) checkpoint in the scored read")
    ap.add_argument("--r0", action="store_true",
                    help="also read the base on 100 rows/cell (homogeneity control)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--layout", choices=["relay", "direct"], default="relay",
                    help="relay = public relay kernel output (cross-account); "
                         "direct = the two private kernels (main account only)")
    ap.add_argument("--relay_ref", default="karthikeyanv2k/lm44m-relay")
    args = ap.parse_args()

    arms = []
    for spec in args.arms.split(","):
        c, _, s = spec.partition(":")
        if c not in ("d1", "d0") or not s.isdigit():
            raise SystemExit(f"bad arm spec: {spec!r}")
        arms.append((c, s))

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    nb = build(args.owner, arms, args.read_base, args.r0, args.layout)
    sources = ([args.relay_ref] if args.layout == "relay"
               else ["karthikeyanv2k/lm44m-pretrain-data",
                     "karthikeyanv2k/lm44m-s2"])
    (out / "p3_arms.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": args.kernel_id,
        "title": args.title,
        "code_file": "p3_arms.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "kernel_sources": sources,
        "dataset_sources": ["karthikeyanv2k/p3-common"],
        "notes": (f"Phase 3 arms ({args.owner}): "
                  f"{', '.join(c + '@' + s for c, s in arms)}. P3_PREREG.json A3; "
                  f"inputs layout={args.layout}; read in-session after training."),
    }, indent=1), encoding="utf-8")
    print(f"wrote {out / 'p3_arms.ipynb'} ({(out / 'p3_arms.ipynb').stat().st_size / 1024:.1f} KB)")
    print(f"  kernel: {args.kernel_id}")
    print(f"  layout: {args.layout}  sources: {sources}")
    print(f"  arms:   {arms}")
    print(f"  base read: {args.read_base}   r0: {args.r0}")


if __name__ == "__main__":
    main()
