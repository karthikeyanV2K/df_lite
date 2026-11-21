"""Stage the frozen Phase-2 read set as a Kaggle dataset (amendment A4).

`data/p2_common` (seed 20261202, audit PASS) is copied into
`kaggle/push_p2_common/` together with `manifest.json`, which records the
sha256 of EVERY cell file. The read kernel verifies every hash before it
scores anything, so the rows read on Kaggle are byte-identical to the rows
that were generated and audited locally.

Usage:
    python scripts/stage_p2_common_dataset.py
    python -m kaggle datasets create -p kaggle/push_p2_common
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/p2_common"
DST = ROOT / "kaggle/push_p2_common"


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

    # FLAT layout: Kaggle's uploader skips subdirectories unless --dir-mode is
    # used, so every cell file is stored at the top level as
    # `<cell>.jsonl`. The read kernel maps the flat names back to the
    # `<cell>/test.jsonl` layout the evaluator expects. The hashes are of the
    # file CONTENTS, so flattening does not change what is verified.
    files: dict[str, str] = {}
    sources: dict[str, str] = {}
    for path in sorted(SRC.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(SRC).as_posix()
        if path.name == "test.jsonl":
            flat = path.parent.name + ".jsonl"       # test_k0/test.jsonl -> test_k0.jsonl
        else:
            flat = path.name                          # meta.json -> meta.json
        dest = DST / flat
        shutil.copy2(path, dest)
        files[flat] = sha256_file(path)
        sources[flat] = rel

    meta = json.loads((SRC / "meta.json").read_text(encoding="utf-8"))
    (DST / "manifest.json").write_text(
        json.dumps({"files": files,
                    "sources": sources,
                    "test_seed": meta.get("test_seed"),
                    "n_test": meta.get("n_test"),
                    "audit_PASS": meta.get("audit", {}).get("PASS"),
                    "note": "sha256 of every file of the frozen Phase-2 read "
                            "set; the read kernel verifies these before "
                            "scoring. `files` maps the flat dataset names to "
                            "their hashes; `sources` maps them back to the "
                            "original <cell>/test.jsonl layout."},
                   indent=2),
        encoding="utf-8")

    (DST / "dataset-metadata.json").write_text(json.dumps({
        "title": "P2 common read set",
        "id": "karthikeyanv2k/p2-common-readset",
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=1), encoding="utf-8")

    total = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file())
    print(f"staged {len(files)} files ({total / 1e6:.2f} MB) -> {DST}")
    for rel, digest in files.items():
        print(f"  {rel:34s} {digest[:16]}...")


if __name__ == "__main__":
    main()
