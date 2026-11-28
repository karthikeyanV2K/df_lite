"""Does the P6 NOTEBOOK actually compile, cell by cell?

The push gate checks hashes, flags, the arm ladder and the import closure.
It does NOT check that every code cell is syntactically valid Python - and a
notebook cell with a syntax error fails at RUNTIME, on Kaggle, after the
session has started and the quota has begun to burn.

This script extracts every code cell from the generated notebook and compiles
it. It is deliberately separate from the push gate so that the gate stays
fast and deterministic, but it must be run before every push.

THE MAGIC PROBLEM
------------------
Eleven of the cells are `%%writefile /kaggle/working/dflite/<path>` cells.
Those are IPython MAGICS, not Python - `ast.parse` rejects every one of
them, which is a FALSE FAILURE. The part that matters is the BODY below the
magic line: that is what gets written to disk, imported by the kernel, and
therefore what has to compile.

So the rule is: strip a leading `%%writefile` (or `%%bash`/`%%sh`) magic
line and compile the body; compile the whole cell otherwise.

AND THE NEGATIVE CONTROL
------------------------
A check that cannot be shown to FAIL is not a check. This script injects a
deliberate syntax error into a copy of the notebook and proves it is caught -
and proves the unmodified notebook passes.

    python scripts/p6_notebook_compile_check.py
"""
from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "kaggle" / "push_p6" / "p6_ul.ipynb"

MAGICS = ("%%writefile", "%%bash", "%%sh", "%%html", "%%javascript")


def cell_python(src: str) -> str | None:
    """The PYTHON part of a code cell, or None if there is none.

    For a `%%writefile` cell that is the body under the magic line - the
    text that will be written to disk and imported. For every other cell it
    is the whole source.
    """
    lines = src.splitlines(keepends=True)
    if lines and lines[0].lstrip().startswith(MAGICS):
        rest = "".join(lines[1:])
        return rest if rest.strip() else None
    return src if src.strip() else None


def check_source(src: str) -> tuple[bool, str]:
    py = cell_python(src)
    if py is None:
        return True, ""
    try:
        ast.parse(py)
    except SyntaxError as e:
        return False, f"line {e.lineno}: {e.msg}" + (
            f"  {e.text.strip()!r}" if e.text else "")
    return True, ""


def scan(nb: dict) -> list[tuple[int, str]]:
    """Every cell that fails to compile -> [(cell_index, why)]."""
    bad: list[tuple[int, str]] = []
    for i, cell in enumerate(nb.get("cells") or []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source") or [])
        ok, why = check_source(src)
        if not ok:
            bad.append((i, why))
    return bad


def main() -> None:
    if not NB.exists():
        print(f"MISSING {NB} - run scripts/build_p6_kernel.py first")
        sys.exit(1)
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = nb["cells"]
    n_code = sum(1 for c in cells if c.get("cell_type") == "code")
    n_magic = sum(
        1 for c in cells
        if c.get("cell_type") == "code"
        and "".join(c.get("source") or "").lstrip().startswith(MAGICS))

    print(f"P6 NOTEBOOK COMPILE CHECK - {len(cells)} cells "
          f"({n_code} code, {n_magic} of them magic cells)")
    print("=" * 72)
    bad = scan(nb)
    for i, why in bad:
        print(f"  cell {i:2d}: SYNTAX ERROR  {why}")
    print(f"  {n_code - len(bad)} of {n_code} code cells compile")

    print()
    print("=" * 72)
    print("NEGATIVE CONTROL - a deliberate syntax error must be caught")
    broken = copy.deepcopy(nb)
    for cell in broken["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source") or "")
        if src.lstrip().startswith(MAGICS):
            continue
        if "import" in src:
            cell["source"] = (src + "\nthis is not python !!!\n").splitlines(
                keepends=True)
            break
    bad2 = scan(broken)
    if bad2:
        print(f"  PASS - the injected error was caught in cell {bad2[0][0]}")
    else:
        print("  FAIL - the injected error was NOT caught. This check is "
              "not working.")
        sys.exit(1)

    print()
    print("=" * 72)
    if bad:
        print("P6 NOTEBOOK COMPILE CHECK FAIL - the kernel would crash at "
              "runtime. DO NOT PUSH.")
        sys.exit(1)
    print("P6 NOTEBOOK COMPILE CHECK PASS")


if __name__ == "__main__":
    main()
