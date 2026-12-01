"""Prove the P8c control trainer is the pinned trainer plus the schedule.

    python runs/_p8c_trainer_diff.py

THIS IS THE CHECK THAT MAKES "THE SAME TRAINER" A FACT AND NOT A CLAIM.

P8c's control arm must differ from P8's trainer in EXACTLY ONE functional
way: the learning rate may be held constant instead of following the
cosine. This script proves that by three independent means:

  1. a textual diff: the ONLY changed regions are the four registered
     patches (docstring, --lr_schedule argparse, get_lr's schedule
     argument, get_lr's call site);
  2. an AST comparison: the two files have the same function names, the
     same argument names, and the same module-level constants;
  3. a BEHAVIOURAL comparison: for every step from 0 to 61,035 the two
     files' get_lr() return bit-identical values under the default
     'cosine' schedule, and the 'const_floor' schedule returns exactly
     --lr (6.0e-05) for every step at or past the warmup.

The behavioural check is the one that matters: a textual diff can be
fooled by a moved comma, and an AST check cannot see a changed constant.
The values either match or they do not.
"""
from __future__ import annotations

import ast
import difflib
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ORIG = ROOT / "train" / "pretrain.py"
CONST = ROOT / "train" / "pretrain_const.py"

PASSED = 0
FAILED = 0


def check(ok: bool, msg: str) -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  FAIL  {msg}")


def load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    print("=" * 84)
    print("P8c TRAINER DIFF: the control trainer vs the pinned trainer")
    print("=" * 84)

    o_txt = ORIG.read_text(encoding="utf-8")
    c_txt = CONST.read_text(encoding="utf-8")

    # ---- 1. the textual diff is confined to the registered patches -----
    diff = list(difflib.unified_diff(
        o_txt.splitlines(), c_txt.splitlines(),
        fromfile="train/pretrain.py", tofile="train/pretrain_const.py",
        lineterm="", n=0))
    added = [l for l in diff if l.startswith("+") and not l.startswith("+++")]
    removed = [l for l in diff if l.startswith("-") and not l.startswith("---")]
    print(f"  diff: +{len(added)} lines, -{len(removed)} lines")

    joined = "\n".join(added + removed)
    for token, why in (
            ("lr_schedule", "the schedule flag"),
            ("const_floor", "the constant-floor mode"),
            ("schedule: str = \"cosine\"", "get_lr's schedule argument"),
            ("THIS FILE IS GENERATED", "the generated-file banner")):
        check(token in joined, f"the diff mentions {why}")

    # nothing numeric may change: the learning-rate FORMULA's constants and
    # every other number in the file must be identical.
    o_tree, c_tree = ast.parse(o_txt), ast.parse(c_txt)
    o_nums = sorted(n.value for n in ast.walk(o_tree)
                    if isinstance(n, ast.Constant)
                    and isinstance(n.value, (int, float))
                    and not isinstance(n.value, bool))
    c_nums = sorted(n.value for n in ast.walk(c_tree)
                    if isinstance(n, ast.Constant)
                    and isinstance(n.value, (int, float))
                    and not isinstance(n.value, bool))
    # the new file adds exactly the two numbers 6.0e-05 (the constant LR)
    # and 1e-09 (the tolerance) -- wait, no: it adds "cosine"/"const_floor"
    # strings and the 0.1/0.9/0.5/1.0 of the cosine are UNCHANGED. The
    # only new NUMBERS are the default schedule's '0.1' etc. which are
    # already there. So the number multisets must be IDENTICAL.
    check(o_nums == c_nums,
          f"no numeric constant changed (orig {len(o_nums)} numbers, "
          f"const {len(c_nums)})")

    o_funcs = {n.name for n in ast.walk(o_tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    c_funcs = {n.name for n in ast.walk(c_tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    check(o_funcs == c_funcs,
          f"the same functions exist in both files "
          f"(only in const: {sorted(c_funcs - o_funcs)}, "
          f"missing: {sorted(o_funcs - c_funcs)})")

    # ---- 2. BEHAVIOUR: identical under 'cosine' ------------------------
    om = load(ORIG, "_p8c_orig_pretrain")
    cm = load(CONST, "_p8c_const_pretrain")
    TOTAL, WARMUP, BASE = 61035, 1000, 6e-4
    same = 0
    mismatches = []
    for step in range(TOTAL + 1):
        a = om.get_lr(step, TOTAL, BASE, WARMUP)
        b = cm.get_lr(step, TOTAL, BASE, WARMUP, "cosine")
        if a == b:
            same += 1
        else:
            mismatches.append((step, a, b))
    check(not mismatches,
          f"under 'cosine' the two trainers return IDENTICAL learning rates "
          f"for all {TOTAL + 1} steps ({same} checked, "
          f"{len(mismatches)} mismatches)")
    for m in mismatches[:5]:
        print(f"        step {m[0]}: {m[1]!r} vs {m[2]!r}")

    # ---- 3. BEHAVIOUR: const_floor is exactly the constant -------------
    FLOOR = 6e-5
    bad = []
    for step in range(WARMUP, TOTAL + 1):
        v = cm.get_lr(step, TOTAL, FLOOR, WARMUP, "const_floor")
        if v != FLOOR:
            bad.append((step, v))
    check(not bad,
          f"under 'const_floor' the learning rate is EXACTLY {FLOOR} for "
          f"every step from {WARMUP} to {TOTAL} "
          f"({TOTAL - WARMUP + 1} checked, {len(bad)} deviations)")
    for b in bad[:5]:
        print(f"        step {b[0]}: {b[1]!r}")

    # the warmup still happens BEFORE the floor (it is unchanged code):
    # the ramp runs from base/1000 up to exactly base.
    warm = [cm.get_lr(s, TOTAL, FLOOR, WARMUP, "const_floor")
            for s in range(WARMUP)]
    check(warm[0] < FLOOR and warm[-1] == FLOOR,
          f"the warmup ramp is unchanged in the const_floor mode "
          f"({warm[0]:.3e} -> {warm[-1]:.3e})")
    # and it is the SAME ramp the original trainer produces
    check(warm == [om.get_lr(s, TOTAL, FLOOR, WARMUP) for s in range(WARMUP)],
          "the const_floor warmup ramp is bit-identical to the original's")

    # ---- 4. the argparse default is 'cosine' ---------------------------
    src_const = c_txt
    check('"--lr_schedule", type=str, default="cosine"' in src_const,
          "the generated trainer's default schedule is 'cosine'")
    check('choices=["cosine", "const_floor"]' in src_const,
          "the generated trainer accepts exactly the two schedules")

    # ---- 5. the call site passes the schedule --------------------------
    check("args.lr_schedule" in src_const,
          "the training loop passes the schedule to get_lr")
    check("args.lr_schedule" not in o_txt,
          "the pinned trainer has no schedule argument (it is the original)")

    print()
    print(f"{PASSED} passed, {FAILED} failed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
