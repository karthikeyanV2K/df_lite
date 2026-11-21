"""Build the portable handover archive.

One zip file that contains everything the project IS - the code, every
preregistration, every result document, the analysis outputs, the runbooks
and the handover documents - and none of the things it merely CONTAINS (the
3.8 GB corpus and the 1.44 GB checkpoints, which are listed in MANIFEST.md
with their hashes and also live on Kaggle).

The archive is meant to be copied to a cloud drive, emailed to yourself, or
dropped on a USB stick. It is the single file a family member needs.

Usage:
    python scripts/build_handover_archive.py
    python scripts/build_handover_archive.py --out X:/somewhere/else.zip
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# excluded by extension or by directory
EXCLUDE_SUFFIXES = {".pt", ".bin", ".jsonl", ".npy", ".zip", ".pyc"}
EXCLUDE_DIRS = {".git", "__pycache__", ".ipynb_checkpoints"}

# always included, even though some would otherwise be skipped
FORCE_INCLUDE = {
    "kaggle/out_data/pretrain_data/tokenizer.json",
    "kaggle/push_p6/p6_ul.ipynb",
    "kaggle/push_p6/kernel-metadata.json",
}


def wanted(path: Path) -> bool:
    rel = path.relative_to(ROOT).as_posix()
    if rel in FORCE_INCLUDE:
        return True
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    if any(part in EXCLUDE_DIRS for part in path.parts):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "df_lite_handover.zip"))
    args = ap.parse_args()
    out = Path(args.out)

    files = [p for p in ROOT.rglob("*")
             if p.is_file() and wanted(p) and not str(p).startswith(str(ROOT / ".git"))]
    total = sum(p.stat().st_size for p in files)

    print(f"archiving {len(files)} files ({total/1e6:.1f} MB uncompressed)")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(ROOT).as_posix())

    h = hashlib.sha256()
    with out.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")
    print(f"sha256 {h.hexdigest()}")

    # sanity: the archive must contain the things that make it a handover
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
    required = ["KNOWLEDGE_TRANSFER.md", "FAMILY_HANDOVER.md", "MANIFEST.md",
                "P6_PREREG.json", "P6_RUNBOOK.md", "P5_RESULT.md",
                "P4_RESULT.md", "model/gpt.py", "train/pretrain_ul.py",
                "eval/p5_induction.py", "scripts/p6_report.py",
                "kaggle/push_p6/p6_ul.ipynb"]
    missing = [r for r in required if r not in names]
    if missing:
        print("MISSING FROM THE ARCHIVE:", missing)
        sys.exit(1)
    print("archive verified: the handover documents, the registered "
          "experiment, the results, the source and the push-ready notebook "
          "are all inside")


if __name__ == "__main__":
    main()
