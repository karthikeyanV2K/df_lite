"""Print the P8 notebook's cells (skipping the embedded source files)."""
import json
import pathlib

nb = json.loads(pathlib.Path("kaggle/push_p8/p8_continue.ipynb")
                .read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = c.get("source", "")
    if isinstance(src, list):
        src = "".join(src)
    lines = src.splitlines()
    print(f"=== cell {i} ({c['cell_type']}) lines={len(lines)} ===")
    if src.startswith("%%writefile"):
        print(src.splitlines()[0])
        print("   ...(embedded source file omitted)...")
    else:
        print(src[:2400])
    print()
