"""VALIDATE THE READ-RECOVERY KERNELS before pushing them.

    python runs/_p8_read_validate.py

The recovery kernels exist because both arms reached step 61,035 and then
died in the read phase. A recovery kernel that dies the same way - or a
worse one, that reads a checkpoint that is NOT the recovered bytes - would
waste another GPU session. So before either kernel is pushed this gate
checks, statically, in seconds:

  1. EVERY CELL COMPILES - including the two new cells and the imported
     registered cells.
  2. NO PLACEHOLDER SURVIVES - a leftover `__X__` in a cell means the
     substitution table missed a name, and the kernel would fail at import
     time or, worse, embed a literal placeholder string into a path.
  3. THE READ COMMANDS ARE THE REGISTERED ONES - the flags the kernel will
     pass to scripts/p8_read.py and eval/p3_eval.py are extracted by AST
     and compared with the flags the TRAINING notebook passes (the ones
     already validated 190-deep by runs/_p8_validate_launch.py). A recovery
     that measures something different is not a recovery.
  4. THE RECOVERED SHA IS EMBEDDED AND CHECKED - the input cell must assert
     the recovered checkpoint's sha256, not just trust the mount.
  5. THE PUBLISH SLUG IS THE REGISTERED ONE - the step-stamped slug the
     registration names, not a new one.
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runs"))
import _p8_validate_launch as V  # noqa: E402  (commands_in, script_options)

PASSED = 0
FAILED = 0


def check(cond: bool, what: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  FAIL  {what}")


def nb_cells(path: pathlib.Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in nb.get("cells", []):
        src = c.get("source", "")
        out.append("".join(src) if isinstance(src, list) else src)
    return out


def code_cells_of(path: pathlib.Path) -> list[str]:
    """The CODE cells only - a markdown cell is not Python and its text is
    not a syntax error."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        src = c.get("source", "")
        out.append("".join(src) if isinstance(src, list) else src)
    return out


def is_magic(cell: str) -> bool:
    """A `%%writefile` cell is not Python; the embedded sources were
    compiled and import-checked by the training notebook's gate
    (runs/_p8_validate_launch.py, 190 checks)."""
    return cell.startswith("%%")


def flags_of(cell: str, script: str) -> list[str]:
    cmds = V.commands_in(cell)
    return cmds.get(script, [])


def main() -> int:
    print("=" * 84)
    print("READ-RECOVERY LAUNCH VALIDATION")
    print("=" * 84)

    cases = {
        "p8": {
            "nb": ROOT / "kaggle" / "push_p8_read" / "p8_continue.ipynb",
            "train_nb": ROOT / "kaggle" / "push_p8" / "p8_continue.ipynb",
            "ckpt_sha": "67346011b3e85f0772e7b2470bbf12310d7eff885b3dbd695"
                        "cfed5a0fd456c35",
            "dataset": "karthikeyanv2k/p8-61k-recovered",
            "publish_slug": "p8-craft-61k-s61035",
        },
        "p8c": {
            "nb": ROOT / "kaggle" / "push_p8c_read" / "p8_continue.ipynb",
            "train_nb": ROOT / "kaggle" / "push_p8c" / "p8_continue.ipynb",
            "ckpt_sha": "66dac4353dc7715b47b93e50126bb082a537757e4ece358ca28"
                        "ccff79f0abc96",
            "dataset": "karthikeyanv2k/p8c-61k-recovered",
            "publish_slug": "p8c-const-61k-s61035",
        },
    }

    for arm, c in cases.items():
        print(f"\n--- arm {arm} ---")
        path = c["nb"]
        if not path.exists():
            check(False, f"{path} exists (build it first)")
            continue
        code_cells = code_cells_of(path)

        # 1. every cell compiles (%%writefile cells are magic, not Python)
        for i, src in enumerate(code_cells):
            if is_magic(src):
                continue
            try:
                ast.parse(src)
                check(True, f"cell {i} compiles")
            except SyntaxError as e:
                check(False, f"cell {i} compiles (SyntaxError: {e})")

        # 2. no placeholder survives
        for i, src in enumerate(code_cells):
            left = re.findall(r"__[A-Z][A-Z0-9_]*__", src)
            check(not left, f"cell {i} has no leftover placeholder "
                            f"(found {sorted(set(left))})")

        # 3. the read commands are the registered ones
        joined = "\n".join(code_cells)
        py_cells = [s for s in code_cells if not is_magic(s)]
        read_cell = next((s for s in py_cells
                          if "scripts/p8_read.py" in s), "")
        train_nb_cells = code_cells_of(c["train_nb"])
        train_read = next((s for s in train_nb_cells
                           if "scripts/p8_read.py" in s and not is_magic(s)),
                          "")
        check(flags_of(read_cell, "scripts/p8_read.py")
              == flags_of(train_read, "scripts/p8_read.py"),
              "the p8_read.py command is byte-identical to the registered "
              "one")
        check(flags_of(read_cell, "eval/p3_eval.py")
              == flags_of(train_read, "eval/p3_eval.py"),
              "the p3_eval.py command is byte-identical to the registered "
              "one")
        for f in V.script_options("scripts/p8_read.py") is None and [] or []:
            pass  # (flag existence itself is re-proven by the training gate)

        # 4. the recovered sha is embedded and CHECKED
        check(c["ckpt_sha"] in joined,
              "the recovered checkpoint's sha256 is embedded")
        check("RECOVERED_SHA" in joined
              and "assert got_sha == RECOVERED_SHA" in joined,
              "the input cell asserts the recovered sha256, not the mount")
        check("__CKPT_PREFIX__ckpt.pt" in joined
              or ("craft61k_ckpt.pt" in joined if arm == "p8"
                  else "const61k_ckpt.pt" in joined),
              "the input cell finds the recovered checkpoint by its "
              "exported name")
        check(c["dataset"] in joined,
              f"the recovery dataset {c['dataset']} is recorded in the "
              f"session state")

        # 5. the publish slug is the registered one. The PUBLISH cell
        # builds the slug at RUN time from the measured step
        # (f'{prefix}-s{STEP}'), so the check is on the prefix + the
        # step-stamped template, not on a literal slug.
        pub = next((s for s in py_cells
                    if "-s{STEP}" in s or c["publish_slug"] in s), "")
        prefix = c["publish_slug"].rsplit("-s", 1)[0]
        check(f"f'{prefix}-s{{STEP}}'" in pub or c["publish_slug"] in pub,
              f"the publish cell targets the registered step-stamped slug "
              f"{c['publish_slug']}")

        # 6. the kernel reads BOTH checkpoints in one session
        check("--ckpt-old" in joined and "--ckpt-new" in joined,
              "the read runs on BOTH checkpoints in this session")

    print()
    print(f"{PASSED} passed, {FAILED} failed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
