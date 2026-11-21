"""Stage the frozen Phase-3 read set as a Kaggle dataset (amendment A5).

`data/p3_common` is copied into `kaggle/push_p3_common/` together with
`manifest.json` (sha256 of EVERY file) and the flat-name -> `<cell>/test.jsonl`
mapping. The arm kernels rebuild the evaluator layout from the flat files and
verify all 17 hashes before training, so the scored rows are the registered
rows.

WHY A DATASET AND NOT IN-KERNEL REGENERATION (A5): the generator is
deterministic per interpreter, but `random.Random` draws differ between
CPython 3.13 and 3.14. Kaggle runs 3.13; this machine runs 3.14, and the same
seeds produced 17/17 different files in-kernel. Re-running the generator on
3.13 locally reproduces `data/p3_common` byte-for-byte, so the frozen bytes are
the registered bytes and they are shipped instead of regenerated.

Usage:
    python scripts/stage_p3_common_dataset.py
    python -m kaggle datasets create -p kaggle/push_p3_common -u -r zip
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/p3_common"
DST = ROOT / "kaggle/push_p3_common"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing read set: {SRC}")
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)

    # FLAT layout: the uploader skips subdirectories, so `<cell>/test.jsonl`
    # becomes `<cell>.jsonl` at the top level. Cell names are unique, so the
    # mapping is reversible; the hashes are of the CONTENTS, which do not
    # change when a file is renamed.
    files: dict[str, str] = {}
    sources: dict[str, str] = {}
    for path in sorted(SRC.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(SRC).as_posix()
        flat = path.parent.name + ".jsonl" if path.name == "test.jsonl" else path.name
        dest = DST / flat
        shutil.copy2(path, dest)
        files[flat] = sha256_file(path)
        sources[flat] = rel

    meta = json.loads((SRC / "meta.json").read_text(encoding="utf-8"))
    (DST / "manifest.json").write_text(
        json.dumps({"files": files,
                    "sources": sources,
                    "read_seed": meta.get("seed"),
                    "control_seed": meta.get("control_seed"),
                    "cells": meta.get("cells"),
                    "n_per_cell": meta.get("n_per_cell"),
                    "n_control": meta.get("n_control"),
                    "audit_PASS": meta.get("audit", {}).get("PASS"),
                    "note": "sha256 of every file of the frozen Phase-3 read "
                            "set. The arm kernels rebuild <cell>/test.jsonl "
                            "from these flat files and verify every hash "
                            "before training. `files` maps the flat dataset "
                            "names to their hashes; `sources` maps them back "
                            "to the evaluator layout."},
                   indent=2),
        encoding="utf-8")

    (DST / "dataset-metadata.json").write_text(json.dumps({
        "title": "P3 common read set",
        "id": "karthikeyanv2k/p3-common",
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=1), encoding="utf-8")

    total = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file())
    print(f"staged {len(files)} files ({total / 1e6:.2f} MB) -> {DST}")
    for rel, digest in files.items():
        print(f"  {rel:34s} {digest[:16]}...")
    print(f"public dataset id: karthikeyanv2k/p3-common")
    print(f"attaches as /kaggle/input/p3-common/<flat name>")


if __name__ == "__main__":
    main()
