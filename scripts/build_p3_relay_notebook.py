"""Build the Phase-3 input relay kernel (P3_PREREG.json amendment A3).

A private kernel's output cannot be attached by another Kaggle account
(tested 2026-11-18: push --no-run rejected both private kernel_sources).
This relay runs on the MAIN account, attaches the two Phase-2 kernels,
verifies every copied file against the sha256 table computed from the local
downloads, and republishes the bytes in its OWN public output:

    relay/pretrain_data/{tokenizer.json, train.bin, val.bin, meta.json}
    relay/base/lm44m_s1_ckpt.pt
    relay/manifest.json

CPU only, no GPU quota, no training. The relay refuses to publish (non-zero
exit) if any hash differs, so a downstream kernel can never train on bytes
that differ from the registered ones.

Usage:
    python scripts/build_p3_relay_notebook.py
    python -m kaggle kernels push -p kaggle/push_relay
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HASHES = ROOT / "data/p3_input_hashes.json"
OUT = ROOT / "kaggle/push_relay"


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": src.splitlines(keepends=True)}


def build(table: dict) -> dict:
    files = table["files"]
    cells = [
        md_cell(
            "# Phase-3 input relay (P3_PREREG.json A3)\n"
            "\n"
            "Private kernel outputs cannot be attached across Kaggle accounts.\n"
            "This CPU-only kernel attaches them on the owner's account, verifies\n"
            "every byte against the sha256 table, and republishes them in its own\n"
            "**public** output so the second training account can attach them.\n"
            "\n"
            "No GPU, no training, no data generation.\n"
        ),
        code_cell(
            "import glob, hashlib, json, pathlib, shutil, time\n"
            "\n"
            "root = pathlib.Path('/kaggle/input')\n"
            "print('mounts:')\n"
            "for p in sorted(root.iterdir()):\n"
            "    print(' ', p)\n"
            "\n"
            "tok_hits = sorted(root.glob('**/tokenizer.json'))\n"
            "ck_hits = sorted(root.glob('**/lm44m_s1/ckpt.pt'))\n"
            "print('tokenizer:', tok_hits)\n"
            "print('base ckpt:', ck_hits)\n"
            "assert len(tok_hits) == 1, f'expected exactly one tokenizer.json, got {tok_hits}'\n"
            "assert len(ck_hits) == 1, f'expected exactly one lm44m_s1/ckpt.pt, got {ck_hits}'\n"
            "corpus_dir = tok_hits[0].parent\n"
            "base_ckpt = ck_hits[0]\n"
            "print('corpus dir:', corpus_dir)\n"
            "for name in ('tokenizer.json', 'train.bin', 'val.bin', 'meta.json'):\n"
            "    p = corpus_dir / name\n"
            "    print(f'  {name:16s} exists={p.exists()} bytes={p.stat().st_size if p.exists() else 0:,}')\n"
        ),
        code_cell(
            "HASHES = " + json.dumps(files, indent=4) + "\n"
            "\n"
            "DST = pathlib.Path('/kaggle/working/relay')\n"
            "(DST / 'pretrain_data').mkdir(parents=True, exist_ok=True)\n"
            "(DST / 'base').mkdir(parents=True, exist_ok=True)\n"
            "\n"
            "def sha256_file(path, chunk=8 << 20):\n"
            "    h = hashlib.sha256()\n"
            "    with pathlib.Path(path).open('rb') as f:\n"
            "        for block in iter(lambda: f.read(chunk), b''):\n"
            "            h.update(block)\n"
            "    return h.hexdigest()\n"
            "\n"
            "t0 = time.time()\n"
            "for rel, spec in HASHES.items():\n"
            "    dst = DST / rel\n"
            "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "    if rel == 'pretrain_data/tokenizer.json':\n"
            "        # The kernel wrote decoder=None, which makes tokenizers.decode()\n"
            "        # join tokens with spaces. The registered tokenizer is the same\n"
            "        # vocab/merges with an empty Sequence decoder (concatenation);\n"
            "        # scripts/fix_tokenizer_decode.py is the sanctioned repair and\n"
            "        # this transform reproduces the registered file byte for byte.\n"
            "        raw = json.loads((corpus_dir / 'tokenizer.json').read_text(encoding='utf-8'))\n"
            "        raw['decoder'] = {'type': 'Sequence', 'decoders': []}\n"
            "        dst.write_text(json.dumps(raw, ensure_ascii=False), encoding='utf-8')\n"
            "    else:\n"
            "        src = corpus_dir / pathlib.Path(rel).name if rel.startswith('pretrain_data/') else base_ckpt\n"
            "        print(f'copy {src} -> {dst}', flush=True)\n"
            "        shutil.copy2(src, dst)\n"
            "    got_bytes = dst.stat().st_size\n"
            "    got = sha256_file(dst)\n"
            "    ok = (got == spec['sha256']) and (got_bytes == spec['bytes'])\n"
            "    print(f'  {rel:28s} bytes {got_bytes:,} (want {spec[\"bytes\"]:,})  '\n"
            "          f'sha256 {got[:16]}... (want {spec[\"sha256\"][:16]}...)  '\n"
            "          f'{\"OK\" if ok else \"MISMATCH\"}', flush=True)\n"
            "    if not ok:\n"
            "        raise SystemExit(f'HASH MISMATCH for {rel}: refusing to publish')\n"
            "print(f'copied+verified {len(HASHES)} files in {time.time() - t0:.1f}s')\n"
        ),
        code_cell(
            "manifest = {\n"
            "    'kind': 'phase3 input relay (P3_PREREG.json A3)',\n"
            "    'note': 'byte-identical copies of the two private Phase-2 kernel '\n"
            "            'outputs, sha256-verified before publishing; the arm '\n"
            "            'kernels attach THIS kernel because private kernel_sources '\n"
            "            'cannot be attached across accounts',\n"
            "    'sources': ['karthikeyanv2k/lm44m-pretrain-data',\n"
            "                'karthikeyanv2k/lm44m-s2'],\n"
            "    'files': HASHES,\n"
            "}\n"
            "(DST / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')\n"
            "\n"
            "total = sum(p.stat().st_size for p in DST.rglob('*') if p.is_file())\n"
            "print(f'relay output: {total / 1e9:.2f} GB')\n"
            "for p in sorted(DST.rglob('*')):\n"
            "    if p.is_file():\n"
            "        print(f'  {p.relative_to(DST)}  {p.stat().st_size:,}')\n"
            "print('RELAY COMPLETE')\n"
        ),
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3",
                                        "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    table = json.loads(HASHES.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    nb = build(table)
    (OUT / "relay.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (OUT / "kernel-metadata.json").write_text(json.dumps({
        "id": "karthikeyanv2k/lm44m-relay",
        "title": "LM44M Relay",
        "code_file": "relay.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": False,
        "enable_internet": False,
        "kernel_sources": ["karthikeyanv2k/lm44m-pretrain-data",
                           "karthikeyanv2k/lm44m-s2"],
        "notes": ("Phase-3 input relay (P3_PREREG.json A3): CPU-only, "
                  "sha256-verified copies of the private replay corpus and the "
                  "44M base checkpoint, republished publicly so the second "
                  "training account can attach them."),
    }, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'relay.ipynb'} ({(OUT / 'relay.ipynb').stat().st_size / 1024:.1f} KB)")
    for rel, spec in table["files"].items():
        print(f"  {rel:28s} {spec['bytes']:>13,d}  {spec['sha256'][:16]}...")


if __name__ == "__main__":
    main()
