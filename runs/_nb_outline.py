"""READ-ONLY: dump the cell structure of a notebook so its cells can be read.

    python runs/_nb_outline.py kaggle/push_p4_s3/p4_craft.ipynb

Prints each cell's index, type, and the first meaningful lines. Used to
copy the PROVEN training invocation and the FIXED-EVAL read cell out of
the P4 craft notebook into P8, so P8 does not re-invent either.
"""
from __future__ import annotations

import json
import pathlib
import sys


def main() -> int:
    p = pathlib.Path(sys.argv[1])
    nb = json.loads(p.read_text(encoding="utf-8"))
    for i, c in enumerate(nb.get("cells", [])):
        src = c.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        lines = [ln for ln in src.splitlines() if ln.strip()]
        head = lines[0][:110] if lines else "(empty)"
        print(f"--- cell {i} [{c.get('cell_type')}] {len(lines)} lines")
        print(f"    {head}")
        for ln in lines[1:6]:
            print(f"      {ln[:110]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
