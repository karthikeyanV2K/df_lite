"""VALIDATE THE P8c LAUNCH PATH before spending a family's GPU quota.

    python runs/_p8c_validate_launch.py

This runs TWO gates:

  1. runs/_p8_validate_launch.py --arm=p8c - every cell compiles, every
     flag the kernel passes is accepted by the script it calls, every
     %%writefile destination is absolute and under the base directory, the
     registered read is tied to the target step, the continuation window is
     enforced, and the published slug follows the ambient account.

  2. runs/_p8c_trainer_diff.py - the control's trainer differs from the
     PINNED trainer in exactly one functional way (the learning-rate
     schedule), and the two return bit-identical learning rates for all
     61,036 steps under the default 'cosine' schedule.

WHY BOTH MATTER
---------------
P8c's whole value is that it is a CONTROL. A control that differs from the
treatment in more than one way is not a control; it is a second experiment.
So the difference between the two trainers must be checked, not asserted -
and the check must be able to fail.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

PASSED = 0
FAILED = 0


def check(cond: bool, what: str) -> None:
    global PASSED, FAILED
    if ok(cond):
        PASSED += 1
    else:
        FAILED += 1
        print(f"  FAIL  {what}")


def ok(cond: bool) -> bool:
    return bool(cond)


def run(script: str, *args: str) -> tuple[int, str]:
    p = subprocess.run([sys.executable, str(ROOT / script), *args],
                       cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=3600)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main() -> int:
    print("=" * 84)
    print("P8C LAUNCH VALIDATION")
    print("=" * 84)

    rc1, out1 = run("runs/_p8_validate_launch.py", "--arm=p8c")
    for line in out1.splitlines():
        if line.startswith("  FAIL") or "passed," in line or "VALIDATION" in line:
            print("  " + line.strip())
    check(rc1 == 0, "the P8c launch path passes the P8 launch gate")

    rc2, out2 = run("runs/_p8c_trainer_diff.py")
    for line in out2.splitlines():
        if line.startswith("  FAIL") or "passed," in line or "diff:" in line:
            print("  " + line.strip())
    check(rc2 == 0, "the control trainer differs from the pinned trainer "
                    "only in the schedule")

    # the generated trainer must be CURRENT: a stale generated file is a
    # control that is not the trainer it claims to be
    rc3, out3 = run("scripts/make_pretrain_const.py", "--check")
    check(rc3 == 0, "train/pretrain_const.py is what the generator makes")
    if rc3 != 0:
        print(out3)

    print()
    print(f"{PASSED} passed, {FAILED} failed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
