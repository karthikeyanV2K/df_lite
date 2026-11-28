"""REMOTE dataset check for P6 - does every input the kernel needs EXIST?

WHY THIS FILE EXISTS
--------------------
The P6 notebook declared two `dataset_sources`:

    karthikeyanv2k/lm44m-pretrain-data     <-- DOES NOT EXIST
    karthikeyanv2k/p4-craft-ckpts          <-- exists

and the push gate checked only that those STRINGS were in the metadata. It
never asked Kaggle whether the dataset existed. The kernel would have
mounted nothing for the corpus and died on `assert tok_hits, 'corpus not
mounted'` - after the push, after the session started, after the quota
began to burn.

And the second one existed but held the checkpoint under the WRONG NAME:
the live dataset has `craft_ckpt.pt` at its root, while the notebook
globbed for `lm126m_craft/ckpt.pt`. That is the same failure with a
different disguise: the dataset was there, and the kernel still could not
find it.

So: this script asks the API what is actually there, and compares it to
what the notebook will actually look for. Read-only - it never uploads,
never versions, never deletes.

    python scripts/p6_dataset_check.py
    python scripts/p6_dataset_check.py --json

EXIT CODE 0 = every input the notebook needs is present with the right
file names. 1 = at least one is missing or wrong.

The file names below are the ones the notebook's VERIFY cell globs for, so
this check and the notebook cannot drift apart silently: the notebook's
globs are in scripts/build_p6_kernel.py (VERIFY_CODE) and the expected
names here are the same strings.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# slug -> (the file names the notebook globs for, a human description)
# The corpus glob is `**/pretrain_data/tokenizer.json` with a sibling
# `train.bin`; the craft glob is `**/craft_ckpt.pt`.
EXPECTED: dict[str, dict] = {
    "karthikeyanv2k/lm44m-pretrain-data": {
        "desc": "the 44M pretrain corpus (train.bin, val.bin, tokenizer.json)",
        "files": ["pretrain_data/tokenizer.json", "pretrain_data/train.bin",
                  "pretrain_data/val.bin"],
        "optional": False,
    },
    "karthikeyanv2k/p4-craft-ckpts": {
        "desc": "the craft checkpoint (the P6 starting point)",
        "files": ["craft_ckpt.pt"],
        "optional": False,
    },
}

TOKEN_FILE = Path.home() / ".kaggle" / "access_token"


def kaggle(*args: str) -> tuple[int, str]:
    env = dict(os.environ)
    if TOKEN_FILE.exists():
        env["KAGGLE_API_TOKEN"] = str(TOKEN_FILE)
    # UTF-8 with replacement: the Kaggle CLI prints a progress bar that is
    # not valid cp1252, and the Windows default encoding made the reader
    # thread die with a UnicodeDecodeError.
    r = subprocess.run([sys.executable, "-m", "kaggle", *args],
                       capture_output=True, text=True, env=env,
                       encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def dataset_files(slug: str) -> list[dict]:
    rc, out = kaggle("datasets", "files", slug, "--format", "json")
    if rc != 0:
        return []
    # The banner line starts with '[' - find the array at the START OF A
    # LINE and use raw_decode so trailing stderr does not break the parse.
    m = re.search(r"(?m)^\s*\[", out)
    if not m:
        return []
    try:
        data, _ = json.JSONDecoder().raw_decode(out[m.start():])
    except Exception:
        return []
    return data or []


def dataset_meta(slug: str) -> dict:
    rc, out = kaggle("datasets", "metadata", slug)
    if rc != 0:
        return {}
    m = re.search(r"(?m)^\s*\{", out)
    if not m:
        return {}
    try:
        data, _ = json.JSONDecoder().raw_decode(out[m.start():])
    except Exception:
        return {}
    return data or {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true",
                    help="print the raw result as JSON")
    a = ap.parse_args()

    report: dict = {"datasets": {}, "ok": True}
    for slug, spec in EXPECTED.items():
        files = dataset_files(slug)
        names = {f.get("name", "") for f in files}
        sizes = {f.get("name", ""): int(f.get("size", 0)) for f in files}
        missing = [n for n in spec["files"] if n not in names]
        meta = dataset_meta(slug)
        is_private = meta.get("isPrivate")
        entry = {
            "exists": bool(files),
            "description": spec["desc"],
            "file_count": len(files),
            "files_present": sorted(n for n in names if n in spec["files"]),
            "missing": missing,
            "is_private": is_private,
            "sizes": {n: sizes.get(n) for n in spec["files"]},
            "ok": bool(files) and not missing,
        }
        report["datasets"][slug] = entry
        if not entry["ok"]:
            report["ok"] = False

    if a.json:
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["ok"] else 1)

    print("P6 REMOTE DATASET CHECK")
    print("=" * 72)
    for slug, e in report["datasets"].items():
        print(f"\n{slug}")
        print(f"  {e['description']}")
        if not e["exists"]:
            print("  MISSING - the dataset does not exist on Kaggle")
            print(f"  FIX: python scripts/stage_p6_corpus.py --upload "
                  f"(then re-run this check)")
            continue
        print(f"  exists, {e['file_count']} file(s), "
              f"isPrivate={e['is_private']}")
        for n, s in (e["sizes"] or {}).items():
            print(f"    {'ok ' if s else 'MISSING'} {n}"
                  f"{f'  {s:,} B' if s else ''}")
        if e["missing"]:
            print(f"  MISSING REQUIRED FILE(S): {', '.join(e['missing'])}")
    print()
    print("=" * 72)
    if report["ok"]:
        print("P6 REMOTE DATASET CHECK PASS - every input the notebook "
              "mounts is present")
        sys.exit(0)
    print("P6 REMOTE DATASET CHECK FAIL - the kernel would not find its "
          "inputs. DO NOT PUSH.")
    sys.exit(1)


if __name__ == "__main__":
    main()
