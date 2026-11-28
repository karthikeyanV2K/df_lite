"""PROVE the P6 mount-discovery bug, and the fix, against a REAL directory tree.

THE BUG
-------
The first P6 push died in 21 seconds on:

    AssertionError: corpus not mounted - expected a directory containing
    tokenizer.json and train.bin under /kaggle/input ...

The corpus WAS mounted. Kaggle's log line proves it:

    mounts:
      /kaggle/input/datasets

Kaggle mounts datasets under `/kaggle/input/datasets/<owner>/<slug>/`, and the
corpus dataset is FLATTENED (no `pretrain_data/` folder), so the FIRST glob
(`**/pretrain_data/tokenizer.json`) correctly finds nothing - and the FALLBACK
glob was written like this:

    tok_hits = [p for p in sorted(root.glob('**/tokenizer.json'))
                if (p.parent / 'train.bin').exists()
                and (p.parent / 'pretrain_data').name != 'pretrain_data']

`(p.parent / 'pretrain_data')` is a PATH CONSTRUCTION. Its `.name` is the last
component of that constructed path, which is ALWAYS the string 'pretrain_data',
whether or not anything exists there. So the third clause is ALWAYS FALSE and
the fallback glob returns NOTHING. It is a tautology wearing a guard's
uniform.

This script proves both halves:
  1. the tautology, on the exact expression, and
  2. that the fixed discovery finds the corpus in a tree shaped like the one
     Kaggle actually creates - and that it REJECTS a wrong tree.

    python runs/_validate_mount_discovery.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

FAILS: list[str] = []


def ok(cond: bool, msg: str, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {msg}")
    else:
        FAILS.append(msg)
        print(f"  FAIL  {msg}")
        if detail:
            for line in detail.strip().splitlines()[-6:]:
                print(f"        {line}")


# ---------------------------------------------------------------- the bug
print("=" * 72)
print("1. the tautology")
print("=" * 72)
for parent in ("/kaggle/input/datasets/karthikeyanv2k/p6-lm44m-pretrain-data",
               "/kaggle/input/p6-lm44m-pretrain-data",
               "/anything/else"):
    p = pathlib.Path(parent)
    name = (p / "pretrain_data").name
    ok(name == "pretrain_data",
       f"(parent / 'pretrain_data').name == 'pretrain_data' for {parent}")
    ok(not (p / "pretrain_data").exists(),
       f"  ...and yet that directory DOES NOT EXIST for {parent}")

print()
print("  => the clause `(p.parent / 'pretrain_data').name != 'pretrain_data'` "
      "is False for EVERY possible parent.")
print("     The fallback glob could never return anything.")

# ------------------------------------------------------------- the fix
print()
print("=" * 72)
print("2. the fixed discovery, on a real tree shaped like Kaggle's")
print("=" * 72)

FIXED = '''
CORPUS_SLUG = 'p6-lm44m-pretrain-data'

def _has_train_bin(p):
    return (p.parent / 'train.bin').exists()

def find_corpus(root):
    cands = [p for p in sorted(root.glob('**/tokenizer.json'))
             if _has_train_bin(p)]
    pref = [p for p in cands if CORPUS_SLUG in p.parts]
    if pref:
        cands = pref
    if not cands:
        return None, None, []
    reg = [p for p in cands if p.parent.name == 'pretrain_data']
    if reg:
        return reg[0], 'pretrain_data/', cands
    return cands[0], 'root/', cands
'''

ns: dict = {}
exec(FIXED, ns)
find_corpus = ns["find_corpus"]


def build_tree(base: pathlib.Path, layout: str) -> pathlib.Path:
    """A directory shaped like what Kaggle actually mounts."""
    if layout == "new":
        d = base / "datasets" / "karthikeyanv2k" / "p6-lm44m-pretrain-data"
        d.mkdir(parents=True)
    elif layout == "old":
        d = base / "p6-lm44m-pretrain-data"
        d.mkdir(parents=True)
    else:  # the registered Phase-2 KERNEL output layout
        d = base / "lm44m-pretrain-data" / "pretrain_data"
        d.mkdir(parents=True)
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    (d / "train.bin").write_bytes(b"x" * 16)
    (d / "val.bin").write_bytes(b"x" * 8)
    # the craft checkpoint dataset, also mounted
    ck = base / "datasets" / "karthikeyanv2k" / "p4-craft-ckpts"
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "craft_ckpt.pt").write_bytes(b"y" * 16)
    return base


for layout, want in (("new", "root/"),
                      ("old", "root/"),
                      ("registered", "pretrain_data/")):
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="mount_"))
    try:
        build_tree(tmp, layout)
        tok, lay, cands = find_corpus(tmp)
        ok(tok is not None and lay == want,
           f"the {layout} layout is found (layout={lay})",
           f"candidates: {cands}")
        ok(tok is not None and (tok.parent / 'train.bin').exists(),
           f"  ...and the corpus directory holds train.bin")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

print()
print("=" * 72)
print("3. the fixed discovery REJECTS a wrong tree")
print("=" * 72)
tmp = pathlib.Path(tempfile.mkdtemp(prefix="mount_bad_"))
try:
    # a dataset with a tokenizer but NO train.bin - not the corpus
    bad = tmp / "datasets" / "karthikeyanv2k" / "some-other-dataset"
    bad.mkdir(parents=True)
    (bad / "tokenizer.json").write_text("{}", encoding="utf-8")
    tok, lay, cands = find_corpus(tmp)
    ok(tok is None,
       "a tokenizer.json with no sibling train.bin is NOT accepted as the corpus",
       f"got {tok}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print()
print("=" * 72)
if FAILS:
    print(f"FAILED: {len(FAILS)} check(s)")
    for f in FAILS:
        print(f"  - {f}")
    sys.exit(1)
print("PASS - the bug is proven and the fixed discovery is proven")
