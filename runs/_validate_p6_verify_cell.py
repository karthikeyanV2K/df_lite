"""PROVE the P6 verification CELL - as it is actually embedded in the notebook -
works, against the REAL corpus bytes and the REAL craft checkpoint.

WHY THIS FILE EXISTS
--------------------
The P6 notebook's input-verification cell is the thing that stands between a
silently broken session and a valid one. It has now failed TWICE:

  push 1  the corpus dataset did not exist (the slug was a NOTEBOOK)
  push 2  'assert tok_hits' - the corpus WAS mounted, but the FALLBACK glob
          was a tautology: `(p.parent / 'pretrain_data').name != 'pretrain_data'`
          is False for every possible parent, because `.name` is the last
          component of a PATH CONSTRUCTION and not an existence check.

The compile check proves the cell is valid Python. It does NOT prove the cell
FINDS the corpus. This script does.

WHAT IT DOES
------------
1. Extracts the verification cell's source FROM THE GENERATED NOTEBOOK - the
   artefact that was pushed - so the test cannot drift from what runs.
2. Builds a directory tree shaped exactly like what Kaggle mounts today
   (`/kaggle/input/datasets/<owner>/<slug>/...`), using HARD LINKS to the
   real tokenizer.json, the real train.bin and the real craft checkpoint.
   The real bytes mean the cell's own sha256 assertions are exercised for
   real, not stubbed out.
3. Runs the cell with the mount root substituted, and requires it to reach
   'INPUTS VERIFIED'.
4. NEGATIVE CONTROLS, each of which must FAIL:
     a. the corpus directory with NO train.bin            -> not accepted
     b. the corpus present but train.bin TRUNCATED        -> size assert fires
     c. the corpus present but the checkpoint TAMPERED    -> sha assert fires
     d. the old tautology expression, on the real tree    -> returns nothing

    python runs/_validate_p6_verify_cell.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "kaggle" / "push_p6" / "p6_ul.ipynb"
REAL_TOK = ROOT / "kaggle" / "out_data" / "pretrain_data" / "tokenizer.json"
REAL_TRAIN = ROOT / "kaggle" / "out_data" / "pretrain_data" / "train.bin"
REAL_VAL = ROOT / "kaggle" / "out_data" / "pretrain_data" / "val.bin"
REAL_CKPT = (ROOT / "kaggle" / "out_p4_s3_v4" / "dflite" / "runs"
             / "lm126m_craft" / "ckpt.pt")

FAILS: list[str] = []


def ok(cond: bool, msg: str, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {msg}")
    else:
        FAILS.append(msg)
        print(f"  FAIL  {msg}")
        if detail:
            for line in detail.strip().splitlines()[-10:]:
                print(f"        {line}")


def verify_cell_source() -> str:
    """The verification cell's source, taken from the PUSHED notebook."""
    nb = json.loads(NB.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source") or [])
        if "def find_corpus" in src:
            return src
    raise SystemExit("the verification cell was not found in the notebook")


def mktemp(prefix: str) -> Path:
    """A temp dir ON THE SAME DRIVE as the artefacts.

    Hard links cannot cross drives on Windows ('The system cannot move the
    file to a different disk drive'), and the whole point of this test is to
    link the REAL bytes rather than copy 5 GB.
    """
    base = ROOT / "runs" / "_mount_test"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))


def build_tree(base: Path, *, with_train: bool = True,
               train_bytes: int | None = None,
               tamper_ckpt: bool = False) -> Path:
    """A tree shaped like Kaggle's current mount layout, with REAL bytes."""
    d = base / "datasets" / "karthikeyanv2k" / "p6-lm44m-pretrain-data"
    d.mkdir(parents=True)
    os.link(REAL_TOK, d / "tokenizer.json")
    os.link(REAL_VAL, d / "val.bin")
    if with_train:
        if train_bytes is None:
            os.link(REAL_TRAIN, d / "train.bin")
        else:
            # a TRUNCATED train.bin: same inode trick is impossible for a
            # different size, so write a sparse file of the wrong length
            with open(d / "train.bin", "wb") as fh:
                fh.truncate(train_bytes)
    ck = base / "datasets" / "karthikeyanv2k" / "p4-craft-ckpts"
    ck.mkdir(parents=True)
    if tamper_ckpt:
        with open(ck / "craft_ckpt.pt", "wb") as fh:
            fh.write(b"not the checkpoint")
    else:
        os.link(REAL_CKPT, ck / "craft_ckpt.pt")
    return base


def run_cell(src: str, mount_root: Path) -> tuple[int, str]:
    """Run the cell with the mount root substituted."""
    patched = src.replace("pathlib.Path('/kaggle/input')",
                          f"pathlib.Path({str(mount_root)!r})")
    if patched == src:
        return 99, "THE MOUNT ROOT WAS NOT SUBSTITUTED - the test would "\
                   "not have exercised the real code"
    script = f"import pathlib\n{patched}\n"
    p = subprocess.run([sys.executable, "-c", script], capture_output=True,
                       text=True, errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


print("=" * 72)
print("0. the artefacts")
print("=" * 72)
for p in (NB, REAL_TOK, REAL_TRAIN, REAL_VAL, REAL_CKPT):
    ok(p.exists(), f"{p.relative_to(ROOT) if p.is_relative_to(ROOT) else p} exists")
if FAILS:
    sys.exit(1)

src = verify_cell_source()
ok("def find_corpus" in src,
   "the verification cell was extracted from the GENERATED NOTEBOOK")
ok("'.name != 'pretrain_data'" not in src,
   "the tautological fallback expression is GONE from the cell")

print()
print("=" * 72)
print("1. the cell verifies the REAL corpus and the REAL checkpoint")
print("=" * 72)
tmp = mktemp("p6mount_")
try:
    build_tree(tmp)
    rc, out = run_cell(src, tmp)
    ok(rc == 0 and "INPUTS VERIFIED" in out,
       "the cell reaches 'INPUTS VERIFIED' on the real bytes", out)
    ok("layout root/" in out,
       "the cell reports the flattened layout it found", out)
    ok("4,000,000,000 B" in out,
       "the cell reports the registered train.bin size", out)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print()
print("=" * 72)
print("2. NEGATIVE CONTROLS - each must FAIL")
print("=" * 72)

# (a) no train.bin -> the corpus must not be found
tmp = mktemp("p6mount_a_")
try:
    build_tree(tmp, with_train=False)
    rc, out = run_cell(src, tmp)
    ok(rc != 0 and "corpus not mounted" in out,
       "(a) a corpus directory with no train.bin is REJECTED", out)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# (b) truncated train.bin -> the size assert must fire
tmp = mktemp("p6mount_b_")
try:
    build_tree(tmp, train_bytes=1_000_000_000)
    rc, out = run_cell(src, tmp)
    ok(rc != 0 and "truncated or wrong" in out,
       "(b) a TRUNCATED train.bin is rejected by the size assert", out)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# (c) tampered checkpoint -> the sha assert must fire
tmp = mktemp("p6mount_c_")
try:
    build_tree(tmp, tamper_ckpt=True)
    rc, out = run_cell(src, tmp)
    ok(rc != 0 and "craft checkpoint sha mismatch" in out,
       "(c) a TAMPERED checkpoint is rejected by the sha assert", out)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# (d) the OLD tautology, on the real tree
print()
print("  (d) the old fallback expression, on the same tree:")
tmp = mktemp("p6mount_d_")
try:
    build_tree(tmp)
    old = ("hits = [p for p in sorted(root.glob('**/tokenizer.json')) "
           "if (p.parent / 'train.bin').exists() and "
           "(p.parent / 'pretrain_data').name != 'pretrain_data']")
    probe = (
        "import pathlib\n"
        f"root = pathlib.Path({str(tmp)!r})\n"
        f"{old}\n"
        "print('OLD_FALLBACK_HITS', len(hits))\n"
    )
    p = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                       text=True, errors="replace")
    n_old = 0
    for line in (p.stdout or "").splitlines():
        if line.startswith("OLD_FALLBACK_HITS"):
            n_old = int(line.split()[-1])
    ok(n_old == 0,
       "    the OLD fallback finds NOTHING on the real tree (0 hits)",
       p.stdout + p.stderr)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print()
print("=" * 72)
if FAILS:
    print(f"FAILED: {len(FAILS)} check(s)")
    for f in FAILS:
        print(f"  - {f}")
    sys.exit(1)
print("PASS - the verification cell finds the real corpus and rejects every "
      "wrong tree")

