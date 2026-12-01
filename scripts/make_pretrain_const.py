"""Generate train/pretrain_const.py from train/pretrain.py.

    python scripts/make_pretrain_const.py           # write it
    python scripts/make_pretrain_const.py --check   # prove it is current

WHY A GENERATED FILE AND NOT A HAND-WRITTEN COPY
-------------------------------------------------
P8c is the constant-floor control arm: the same model, the same corpus, the
same tokens, the same batch, the same seed, the same optimiser and the same
data stream as P8, with EXACTLY ONE functional difference - the learning
rate is held at 6.0e-05 instead of following the restarted cosine.

A hand-written copy of a 400-line trainer would drift from the trainer it
claims to be, and "the control arm used the same trainer" would stop being
a checked fact and become a claim. So the control's trainer is GENERATED
from the pinned one by this script, with three exact patches, and
runs/_p8c_validate_launch.py DIFFS the result against the original and
fails if anything other than those three patches changed.

The three patches:
  1. the module docstring gains one paragraph saying what this file is
  2. argparse gains --lr_schedule {cosine,const_floor}, default cosine
  3. get_lr() gains a `schedule` argument, and the call site passes it
`--lr_schedule cosine` (the default) reproduces the original trainer's
behaviour EXACTLY, so the two files are interchangeable for every other
purpose.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "train" / "pretrain.py"
DST = ROOT / "train" / "pretrain_const.py"

DOC_ANCHOR = '''      --batch_size 64 --steps 15000 --lr 6e-4 --save_every 500 --device cuda
"""
'''

DOC_NEW = '''      --batch_size 64 --steps 15000 --lr 6e-4 --save_every 500 --device cuda

THIS FILE IS GENERATED - DO NOT EDIT IT.

    python scripts/make_pretrain_const.py

It is train/pretrain.py with exactly one functional change: the learning-rate
schedule can be held CONSTANT instead of following the cosine. That is the
P8c control arm (P8C_PREREG.json): the same model, the same corpus, the same
tokens, the same batch, the same seed, the same optimiser and the same data
stream as P8, with the learning rate held at 6.0e-05 (the floor the
45,000-step cosine finished at) from the resume point to step 61,035.

With `--lr_schedule cosine` (the default) this file behaves EXACTLY like
train/pretrain.py. The launch gate for P8c diffs the two files and fails if
anything other than the registered patches differs.
"""
'''

ARG_ANCHOR = '''    ap.add_argument("--warmup", type=int, default=300)
'''

ARG_NEW = '''    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--lr_schedule", type=str, default="cosine",
                    choices=["cosine", "const_floor"],
                    help="the learning-rate schedule: 'cosine' anneals from "
                         "--lr to 0.1*--lr over --steps (the original "
                         "behaviour); 'const_floor' holds --lr CONSTANT "
                         "after the warmup, and --lr IS then the constant "
                         "value. P8c's control arm uses const_floor with "
                         "--lr 6e-05.")
'''

LR_OLD = '''def get_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))
'''

LR_NEW = '''def get_lr(step: int, total: int, base: float, warmup: int,
           schedule: str = "cosine") -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    if schedule == "const_floor":
        # The P8c control arm: the learning rate is held CONSTANT at `base`.
        # `base` is the constant value itself (6.0e-05 in P8c), NOT a peak
        # that decays to a floor - so the name of the mode says exactly what
        # it does.
        return base
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))
'''

CALL_OLD = '''        lr = get_lr(step, args.steps, args.lr, args.warmup)
'''

CALL_NEW = '''        lr = get_lr(step, args.steps, args.lr, args.warmup,
                    args.lr_schedule)
'''

PATCHES = (
    ("module docstring", DOC_ANCHOR, DOC_NEW),
    ("argparse --lr_schedule", ARG_ANCHOR, ARG_NEW),
    ("get_lr schedule argument", LR_OLD, LR_NEW),
    ("get_lr call site", CALL_OLD, CALL_NEW),
)


def build() -> str:
    src = SRC.read_text(encoding="utf-8")
    for name, old, new in PATCHES:
        if src.count(old) != 1:
            raise SystemExit(f"patch '{name}' does not apply exactly once "
                             f"(found {src.count(old)}) - the pinned trainer "
                             f"changed and this generator must be updated")
        src = src.replace(old, new)
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="prove the file on disk is what this generator makes")
    args = ap.parse_args()
    want = build()
    if args.check:
        if not DST.exists():
            print(f"MISSING {DST}")
            print("0 passed, 1 failed")
            return 1
        got = DST.read_text(encoding="utf-8")
        same = got == want
        print(f"{'MATCH' if same else 'DIFFERS':<8} {DST}")
        print(f"sha256 {hashlib.sha256(want.encode('utf-8')).hexdigest()}")
        # A parsable summary, because scripts/verify_all.py treats a check
        # whose output cannot be parsed as a FAILURE, not a skip.
        print(f"{1 if same else 0} passed, {0 if same else 1} failed")
        return 0 if same else 1
    DST.write_text(want, encoding="utf-8")
    print(f"wrote {DST} ({len(want.encode('utf-8')):,} B)")
    print(f"sha256 {hashlib.sha256(want.encode('utf-8')).hexdigest()}")
    print(f"source sha256 {hashlib.sha256(SRC.read_bytes()).hexdigest()}")
    print(f"patches applied: {len(PATCHES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
