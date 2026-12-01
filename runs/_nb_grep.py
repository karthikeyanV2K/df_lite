"""READ-ONLY: print the notebook cells that match a regex.

    python runs/_nb_grep.py kaggle/push_p6/p6_ul.ipynb "train\.bin|CORPUS"

A notebook's source is stored as a list of strings, so a line-oriented grep
of the .ipynb file is useless. This joins each cell's source and prints the
whole cell when it matches.
"""
from __future__ import annotations

import pathlib
import re
import sys


def main() -> int:
    p = pathlib.Path(sys.argv[1])
    pat = re.compile(sys.argv[2])
    nb = __import__("json").loads(p.read_text(encoding="utf-8"))
    for i, c in enumerate(nb.get("cells", [])):
        src = c.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        if pat.search(src):
            print(f"===== cell {i} [{c.get('cell_type')}] =====")
            print(src)
    return 0


if __name__ == "__main__":
    sys.exit(main())
