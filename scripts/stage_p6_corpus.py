"""Stage and upload the P6 CORPUS dataset - the input that does not exist yet.

THE SITUATION
-------------
`karthikeyanv2k/lm44m-pretrain-data` is declared in the P6 kernel's
`dataset_sources` and it DOES NOT EXIST on Kaggle - not on this account and
not on any of the other three. The corpus is on the local disk at
`kaggle/out_data/pretrain_data/` (train.bin 4.0 GB, val.bin 10 MB,
tokenizer.json 465 KB, meta.json), but it was never staged and uploaded.

Meanwhile `karthikeyanv2k/p4-craft-ckpts` DOES exist, and holds the craft
checkpoint as `craft_ckpt.pt` at its root (not as `lm126m_craft/ckpt.pt`).

WHAT THIS DOES
--------------
  --stage   build kaggle/push_p6_corpus/ with a dataset-metadata.json and
            HARD LINKS to the corpus files (no 4 GB copy on Windows/NTFS)
  --upload  upload it, using `datasets version` when the slug already
            exists, and then VERIFY the uploaded bytes against the staged
            bytes
  (neither) print what would happen

THE TWO TRAPS THIS SCRIPT EXISTS TO AVOID
------------------------------------------
1. `kaggle datasets create` on an EXISTING slug returns rc=0 and does
   NOTHING. The upload must use `version` for an existing slug.
2. `datasets version` returns rc=0 IMMEDIATELY while the bytes are still
   uploading. So the verification must POLL until the on-Kaggle size of
   train.bin matches the staged size - checking once, a second later,
   compares the NEW staged size against the OLD dataset and reports a
   false failure. This exact mistake killed three corpus builds.

Usage:
    python scripts/stage_p6_corpus.py --stage
    python scripts/stage_p6_corpus.py --upload
    python scripts/stage_p6_corpus.py --stage --upload
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_SRC = ROOT / "kaggle" / "out_data" / "pretrain_data"
STAGE = ROOT / "kaggle" / "push_p6_corpus"
SLUG = "karthikeyanv2k/p6-lm44m-pretrain-data"
# THE TITLE MUST BE UNIQUE ACROSS DATASETS *AND* NOTEBOOKS ON KAGGLE, AND
# SO MUST THE SLUG.
#
# THE FIRST TWO ATTEMPTS BOTH FAILED, AND THE ERROR MESSAGE WAS MISLEADING:
#
#   attempt 1: title "P6 44M pretrain corpus", slug "lm44m-pretrain-data"
#   attempt 2: title "lm44m pretrain data 4GB", slug "lm44m-pretrain-data"
#   both:     "Dataset creation error: The requested title ... is already in
#              use by a notebook. Please choose another title."
#
# The obvious reading - "the title collides" - was WRONG. Changing the title
# did not help, because the check is on the SLUG. `kaggle kernels list -m`
# shows:
#
#     karthikeyanv2k/lm44m-pretrain-data,LM44M Pretrain Data,...
#
# `lm44m-pretrain-data` is a NOTEBOOK (the Phase-2 corpus-building kernel),
# not a dataset. Kaggle refuses to create a dataset whose slug a notebook
# already owns, and reports it as a TITLE collision. The deltakeep project
# already knows this: it creates a notebook `corpus-v3-<src>` and a dataset
# `corpus-v3-<src>-data` for exactly this reason.
#
# PROVEN, not assumed: scripts/slug_probe.py created a 1-BYTE dataset with
# the old slug and a brand-new title and got the SAME error, then created one
# with a fresh slug and got "Your private Dataset is being created". Cost:
# seconds, instead of the ~20 minutes a 3 GB upload costs.
#
# The new slug and title are therefore PROVEN to create, and the corpus bytes
# are the REGISTERED bytes: train.bin 4,000,000,000 B sha256 a57430fc... and
# val.bin 10,000,000 B sha256 85f414dd..., which are exactly the hashes
# data/p3_input_hashes.json pins for the Phase-2 kernel output that the craft
# checkpoint was trained on.
TITLE = "P6 LM44M pretrain data"

FILES = ["train.bin", "val.bin", "tokenizer.json", "meta.json"]
# the name the notebook's glob looks for: <parent>/pretrain_data/tokenizer.json
# The Kaggle mount flattens a dataset's files into /kaggle/input/<slug>/, so
# the corpus must be uploaded with the files under a `pretrain_data/` FOLDER.
SUBDIR = "pretrain_data"

TOKEN_FILE = Path.home() / ".kaggle" / "access_token"


def kaggle(*args: str) -> tuple[int, str]:
    env = dict(os.environ)
    if TOKEN_FILE.exists():
        env["KAGGLE_API_TOKEN"] = str(TOKEN_FILE)
    # The Kaggle CLI prints a progress bar that is NOT valid cp1252, and the
    # Windows default encoding made the reader thread die with
    # "UnicodeDecodeError: 'charmap' codec can't decode byte 0x8f". The
    # upload still worked, but the traceback is noise that hides the real
    # error. Decode as UTF-8 and replace what is not valid.
    r = subprocess.run([sys.executable, "-m", "kaggle", *args],
                       capture_output=True, text=True, env=env,
                       encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def dataset_exists(slug: str) -> bool:
    rc, out = kaggle("datasets", "list", "-m", "-v", "--page-size", "200")
    return rc == 0 and any(line.startswith(slug + ",")
                           for line in out.splitlines())


def stage() -> int:
    if not CORPUS_SRC.is_dir():
        print(f"MISSING {CORPUS_SRC} - the local corpus is not there")
        return 1
    missing = [f for f in FILES if not (CORPUS_SRC / f).exists()]
    if missing:
        print(f"MISSING corpus file(s): {missing}")
        return 1

    target = STAGE / SUBDIR
    if STAGE.exists():
        shutil.rmtree(STAGE)
    target.mkdir(parents=True)
    for f in FILES:
        src = CORPUS_SRC / f
        dst = target / f
        try:
            os.link(src, dst)          # hard link: no 4 GB copy
            how = "hardlink"
        except OSError:
            shutil.copyfile(src, dst)
            how = "copy"
        print(f"  {f:16s} {dst.stat().st_size:>14,} B  ({how})")

    (STAGE / "dataset-metadata.json").write_text(json.dumps({
        "title": TITLE,
        "id": SLUG,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }, indent=2), encoding="utf-8")
    print(f"staged {STAGE}")
    return 0


def report_cli_output(out: str, rc: int) -> bool:
    """Print what the Kaggle CLI actually said, and say whether it worked.

    THE KAGGLE CLI PRINTS ITS MESSAGES FIRST AND ITS PROGRESS BAR LAST.
    Taking `out.strip()[-800:]` therefore showed ONLY the progress bar and
    HID the one line that says whether the upload was accepted - which is
    how two failed uploads looked identical to a successful one.

    It also returns rc=0 while PRINTING AN ERROR: `datasets create` on an
    existing slug is a silent no-op, and a slug collision is reported in
    prose with a zero exit code. So the message is checked as well as the
    exit code.

    Returns True when the CLI said the dataset was created.
    """
    lines = out.splitlines()
    msgs = [ln for ln in lines
            if ln.strip() and not re.match(r"^\s*\d+%\|", ln)
            and "B/s]" not in ln and "?B/s]" not in ln]
    if msgs:
        print("--- kaggle messages ---")
        for ln in msgs:
            print(f"  {ln.rstrip()}")
    else:
        print("  (the CLI printed no message - only a progress bar)")
    # the tail is still worth showing, because that is where the ERROR is
    tail = [ln for ln in lines if ln.strip()][-6:]
    if tail and (not msgs or tail[-1].strip() not in [m.strip() for m in msgs]):
        print("--- kaggle output tail ---")
        for ln in tail:
            print(f"  {ln.rstrip()}")
    if rc != 0:
        return False
    low = out.lower()
    if ("error" in low or "already in use" in low
            or ("is being created" not in low
                and "successfully created" not in low)):
        print("THE KAGGLE CLI REPORTED AN ERROR (rc=0 is not proof - "
              "`datasets create` on an existing slug is a SILENT NO-OP)")
        return False
    return True


def upload() -> int:
    if not (STAGE / "dataset-metadata.json").exists():
        print("nothing staged - run --stage first")
        return 1
    want = (STAGE / SUBDIR / "train.bin").stat().st_size
    exists = dataset_exists(SLUG)
    if exists:
        print(f"{SLUG} already exists -> `datasets version` "
              f"(create on an existing slug is a SILENT NO-OP)")
        cmd = ("datasets", "version", "-p", str(STAGE), "-r", "zip",
               "--dir-mode", "zip")
    else:
        cmd = ("datasets", "create", "-p", str(STAGE), "-r", "zip",
               "--dir-mode", "zip")
    rc, out = kaggle(*cmd)
    print(f"rc={rc}")
    if not report_cli_output(out, rc):
        return 1

    # VERIFY - and POLL, because the upload is asynchronous.
    print(f"verifying the uploaded bytes (staged train.bin = {want:,} B)...")
    got = -1
    deadline = time.time() + 3600          # a 4 GB upload can take a while
    last = -1
    while time.time() < deadline:
        rc2, out2 = kaggle("datasets", "files", SLUG, "--format", "json")
        if rc2 == 0:
            import re
            m = re.search(r"(?m)^\s*\[", out2)
            if m:
                try:
                    data, _ = json.JSONDecoder().raw_decode(out2[m.start():])
                except Exception:
                    data = []
                for f in (data or []):
                    if f.get("name", "").endswith("train.bin"):
                        got = int(f.get("size", 0))
        if got == want:
            break
        if got != last:
            print(f"  ... on Kaggle {got:,} B, staged {want:,} B "
                  f"- waiting for the upload")
            last = got
        time.sleep(30)
    print(f"UPLOAD_VERIFY staged={want:,} on_kaggle={got:,}")
    if got != want:
        print("UPLOAD_VERIFY FAILED - the dataset on Kaggle does not contain "
              "the corpus that was staged. The kernel would read a STALE or "
              "EMPTY corpus.")
        return 2
    print("UPLOAD_VERIFY OK")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true",
                    help="build kaggle/push_p6_corpus/ from the local corpus")
    ap.add_argument("--upload", action="store_true",
                    help="upload the staged corpus and verify the bytes")
    a = ap.parse_args()
    if not a.stage and not a.upload:
        print(__doc__)
        print(f"local corpus : {CORPUS_SRC}")
        print(f"stage dir    : {STAGE}")
        print(f"slug         : {SLUG}")
        return
    rc = 0
    if a.stage:
        rc = stage()
        if rc:
            sys.exit(rc)
    if a.upload:
        rc = upload()
        if rc:
            sys.exit(rc)
    print("\nnow run: python scripts/p6_dataset_check.py")


if __name__ == "__main__":
    main()
