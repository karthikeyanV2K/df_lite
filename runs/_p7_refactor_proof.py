"""Did the refactor change any output?

scripts/p7_run.py's construction was extracted into build_arm_sampler() and
arm_completion() so that the selftest could IMPORT the runner's construction
instead of re-implementing it (P7 amendment A8). That touched the code path
that produced every published arm.

So the control C0 and the primary arm C1b were RE-RUN on the refactored code
and compared with the published files. The comparison is on the COMPLETION
TEXTS, token for token, and on every summary metric - not on the headline
numbers, which can agree while the underlying samples differ.

Read-only. One-shot. Exit code 0 = the refactor changed nothing.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OLD = ROOT / "runs" / "p7_refactor_check"
NEW = ROOT / "runs" / "p7"

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def main() -> int:
    for arm in ("C0", "C1b"):
        old = json.loads((OLD / f"{arm}.json").read_text(encoding="utf-8"))
        new = json.loads((NEW / f"{arm}.json").read_text(encoding="utf-8"))

        same_text = sum(a["text"] == b["text"]
                        for a, b in zip(old["rows"], new["rows"]))
        check(f"{arm}: all 20 completions byte-identical", same_text == 20,
              f"{same_text}/20")

        # every token id
        same_ids = sum(a.get("ids") == b.get("ids")
                       for a, b in zip(old["rows"], new["rows"]))
        check(f"{arm}: every generated token id identical", same_ids == 20,
              f"{same_ids}/20")

        # every per-row metric
        keys = sorted(set(old["rows"][0]) | set(new["rows"][0]))
        mismatches = []
        for k in keys:
            for i, (a, b) in enumerate(zip(old["rows"], new["rows"])):
                if a.get(k) != b.get(k):
                    mismatches.append((i, k))
        check(f"{arm}: every per-row metric identical", not mismatches,
              f"{len(mismatches)} mismatches: {mismatches[:5]}")

        # every summary metric
        sk = sorted(set(old["summary"]) | set(new["summary"]))
        smis = [(k, old["summary"].get(k), new["summary"].get(k))
                for k in sk if old["summary"].get(k) != new["summary"].get(k)]
        check(f"{arm}: every summary metric identical", not smis, f"{smis}")

        # the metadata that says what was run
        for k in ("arm", "kind", "head_set", "head_set_name", "trigger_k",
                  "ckpt_step", "max_new", "seed", "n_prompts", "device"):
            check(f"{arm}: {k} unchanged", old.get(k) == new.get(k),
                  f"{old.get(k)!r} vs {new.get(k)!r}")

        print(f"  {arm}: loop {old['summary']['loop_rate']:.1%} -> "
              f"{new['summary']['loop_rate']:.1%}   "
              f"copy8 {old['summary']['copy8']:.6f} -> "
              f"{new['summary']['copy8']:.6f}")

    print()
    print("=" * 76)
    print(f"{PASS} passed, {FAIL} failed")
    print("=" * 76)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
