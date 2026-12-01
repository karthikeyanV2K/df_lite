"""READ-ONLY: print the FULL source of one notebook cell.

    python runs/_nb_cell.py kaggle/push_p4_s3/p4_craft.ipynb 23
"""
from __future__ import annotations

import json
import pathlib
import sys


def main() -> int:
    p = pathlib.Path(sys.argv[1])
    want = int(sys.argv[2])
    nb = json.loads(p.read_text(encoding="utf-8"))
    for i, c in enumerate(nb.get("cells", [])):
        if i != want:
            continue
        src = c.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        print(f"===== cell {i} [{c.get('cell_type')}] =====")
        print(src)
    return 0


if __name__ == "__main__":
    sys.exit(main())
