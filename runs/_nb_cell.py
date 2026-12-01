"""Print one cell's source from a notebook, by index or by a marker.

    python runs/_nb_cell.py kaggle/push_p8c/p8_continue.ipynb 2
    python runs/_nb_cell.py kaggle/push_p8c/p8_continue.ipynb --find cmd_args
"""
import json
import pathlib
import sys

nb_path = pathlib.Path(sys.argv[1])
nb = json.loads(nb_path.read_text(encoding="utf-8"))
cells = []
for c in nb["cells"]:
    src = c.get("source", "")
    if isinstance(src, list):
        src = "".join(src)
    cells.append((c.get("cell_type"), src))

if len(sys.argv) > 2 and sys.argv[2] == "--find":
    marker = sys.argv[3]
    for i, (kind, src) in enumerate(cells):
        if marker in src:
            print(f"=== cell {i} ({kind}) ===")
            print(src)
    sys.exit(0)

i = int(sys.argv[2])
kind, src = cells[i]
print(f"=== cell {i} ({kind}) ===")
print(src)
