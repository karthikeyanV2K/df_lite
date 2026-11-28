"""PROVE, cheaply, that the Kaggle dataset TITLE was not the blocker - the
SLUG was - and find a slug+title that will actually create.

Why this exists
---------------
The P6 corpus dataset upload failed TWICE with a 3 GB zip each time
(about 20 minutes of upload per attempt). The first failure said:

    Dataset creation error: The requested title "P6 44M pretrain corpus"
    is already in use by a notebook. Please choose another title.

Changing the TITLE to "lm44m pretrain data 4GB" did NOT fix it - the
second upload also ended with no dataset. The real reason is visible in
`kaggle kernels list`:

    karthikeyanv2k/lm44m-pretrain-data,LM44M Pretrain Data,...

`lm44m-pretrain-data` is a NOTEBOOK, not a dataset. Kaggle's uniqueness
check is on the dataset SLUG, and the CLI reports a slug collision as a
TITLE collision. The deltakeep project already knows this: it creates a
notebook `corpus-v3-<src>` and a dataset `corpus-v3-<src>-data` for
exactly this reason.

This script tests the hypothesis with a 1-BYTE dataset instead of a 3 GB
one, so it costs seconds instead of twenty minutes:

    TEST A  id karthikeyanv2k/lm44m-pretrain-data       -> expect FAIL
    TEST B  id karthikeyanv2k/p6-lm44m-pretrain-data-v2  -> expect SUCCESS

Any dataset created by a test is DELETED again by this script.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(os.environ.get("TEMP", ".")) / "kaggle_slug_test"


def kaggle(*args: str) -> tuple[int, str]:
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-m", "kaggle", *args],
                       capture_output=True, text=True, env=env,
                       encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def try_create(slug: str, title: str) -> tuple[bool, str]:
    if TMP.exists():
        shutil.rmtree(TMP, ignore_errors=True)
    (TMP / "probe").mkdir(parents=True, exist_ok=True)
    (TMP / "probe" / "probe.txt").write_text("slug probe\n", encoding="utf-8")
    (TMP / "dataset-metadata.json").write_text(json.dumps({
        "title": title,
        "id": slug,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }, indent=2), encoding="utf-8")
    rc, out = kaggle("datasets", "create", "-p", str(TMP),
                     "-r", "zip", "--dir-mode", "zip")
    low = out.lower()
    ok = ("successfully created" in low) or ("created" in low and
                                             "error" not in low)
    if not ok:
        rc = 1
    return ok, out.strip()


def delete(slug: str) -> None:
    rc, out = kaggle("datasets", "delete", slug, "--yes")
    print(f"    delete {slug}: rc={rc} {out.strip()[-200:]}")


def main() -> None:
    print("=" * 72)
    print("TEST A - the slug that a NOTEBOOK already owns")
    print("=" * 72)
    ok, out = try_create("karthikeyanv2k/lm44m-pretrain-data",
                         "P6 LM44M pretrain data probe A")
    print(f"  created: {ok}")
    for line in out.splitlines()[-8:]:
        print(f"    {line}")
    if ok:
        delete("karthikeyanv2k/lm44m-pretrain-data")

    print()
    print("=" * 72)
    print("TEST B - a fresh slug with a matching title")
    print("=" * 72)
    ok, out = try_create("karthikeyanv2k/p6-lm44m-pretrain-data-v2",
                         "P6 LM44M pretrain data v2")
    print(f"  created: {ok}")
    for line in out.splitlines()[-8:]:
        print(f"    {line}")
    if ok:
        delete("karthikeyanv2k/p6-lm44m-pretrain-data-v2")

    print()
    print("=" * 72)
    if not ok:
        print("TEST B FAILED - do not start a 3 GB upload with this slug")
        sys.exit(1)
    print("TEST B PASSED - the slug and the title are both free")


if __name__ == "__main__":
    main()
