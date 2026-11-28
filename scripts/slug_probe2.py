"""Probe the CLEAN slug (no -v2 suffix) and delete the leftover test dataset.

Two jobs, both cheap:

  1. Delete `karthikeyanv2k/p6-lm44m-pretrain-data-v2`, the probe dataset that
     TEST B created (the first delete attempt used the wrong CLI syntax:
     `-d` is not a flag of `kaggle datasets delete`, the slug is a
     POSITIONAL argument).
  2. Probe `karthikeyanv2k/p6-lm44m-pretrain-data` - the clean slug - with a
     1-byte dataset, so that the 3 GB upload is only started against a
     slug+title pair that is PROVEN to create.

    python scripts/slug_probe2.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TMP = Path(os.environ.get("TEMP", ".")) / "kaggle_slug_test2"
LEFTOVER = "karthikeyanv2k/p6-lm44m-pretrain-data-v2"
CLEAN = "karthikeyanv2k/p6-lm44m-pretrain-data"
CLEAN_TITLE = "P6 LM44M pretrain data"


def kaggle(*args: str) -> tuple[int, str]:
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-m", "kaggle", *args],
                       capture_output=True, text=True, env=env,
                       encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def main() -> None:
    print("=== 1. delete the leftover probe dataset ===")
    rc, out = kaggle("datasets", "delete", LEFTOVER, "--yes")
    print(f"  rc={rc}")
    for line in out.strip().splitlines()[-4:]:
        print(f"    {line}")

    print()
    print("=== 2. probe the CLEAN slug with a 1-byte dataset ===")
    if TMP.exists():
        shutil.rmtree(TMP, ignore_errors=True)
    (TMP / "probe").mkdir(parents=True, exist_ok=True)
    (TMP / "probe" / "probe.txt").write_text("slug probe\n", encoding="utf-8")
    (TMP / "dataset-metadata.json").write_text(json.dumps({
        "title": CLEAN_TITLE,
        "id": CLEAN,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }, indent=2), encoding="utf-8")
    rc, out = kaggle("datasets", "create", "-p", str(TMP),
                     "-r", "zip", "--dir-mode", "zip")
    low = out.lower()
    ok = "is being created" in low or "successfully created" in low
    for line in out.strip().splitlines()[-6:]:
        print(f"    {line}")
    print(f"  created: {ok}")

    if ok:
        rc, out = kaggle("datasets", "delete", CLEAN, "--yes")
        print(f"  probe dataset deleted: rc={rc}")
        print()
        print(f"PROVEN CLEAN: {CLEAN} / title {CLEAN_TITLE!r}")
        return
    print()
    print("the clean slug does NOT create - use the -v2 slug")
    sys.exit(1)


if __name__ == "__main__":
    main()
