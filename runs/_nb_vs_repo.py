"""READ-ONLY: compare the sources embedded in a notebook with the repo's files.

    python runs/_nb_vs_repo.py kaggle/push_p4_s3/p4_craft.ipynb

The %%writefile cells carry the source the kernel actually runs. If the repo's
copy has drifted from the notebook's copy, then "run the notebook" and "run
the repo" are different experiments - and that must be known BEFORE a GPU
hour is spent, not after.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAIRS = {
    3: "model/gpt.py",
    5: "train/pretrain.py",
    7: "train/cpt_bpe.py",
    13: "eval/p3_eval.py",
    15: "eval/sample_text.py",
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def body(src: str) -> str:
    """The text after %%writefile <path>, which is the file's content."""
    m = re.search(r"%%writefile\s+\S+\s*\n", src)
    return src[m.end():] if m else src


def main() -> int:
    p = pathlib.Path(sys.argv[1])
    nb = json.loads(p.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    print(f"{'notebook cell':<16} {'repo file':<24} {'match':<7} "
          f"{'nb sha256':<18} {'repo sha256':<18}")
    print("-" * 90)
    allok = True
    for idx, rel in PAIRS.items():
        src = cells[idx].get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        nb_text = body(src)
        repo_path = ROOT / rel
        repo_text = (repo_path.read_text(encoding="utf-8")
                     if repo_path.exists() else "")
        # the notebook cell ends with the file's content; trailing newline
        # differences are noise, real differences are not
        same = nb_text.strip() == repo_text.strip()
        allok &= same
        print(f"cell {idx:<10} {rel:<24} {'YES' if same else 'NO':<7} "
              f"{sha(nb_text.encode())[:16]:<18} {sha(repo_text.encode())[:16]:<18}")
        if not same:
            a = nb_text.strip().splitlines()
            b = repo_text.strip().splitlines()
            print(f"    notebook {len(a)} lines, repo {len(b)} lines")
            shown = 0
            for i in range(max(len(a), len(b))):
                la = a[i] if i < len(a) else "<missing>"
                lb = b[i] if i < len(b) else "<missing>"
                if la != lb:
                    print(f"    line {i+1}:")
                    print(f"      nb  : {la[:120]}")
                    print(f"      repo: {lb[:120]}")
                    shown += 1
                    if shown >= 12:
                        print("      ... (more differences)")
                        break
    print()
    print("ALL MATCH" if allok else "DRIFT: the notebook and the repo differ")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
