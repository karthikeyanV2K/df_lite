"""NEGATIVE CONTROL for scripts/p6_push_check.py.

WHY THIS FILE EXISTS
--------------------
The P6 push gate once PASSED on a notebook that could not run. The notebook
embedded 8 sources; `eval/fast_sample.py` and `scripts/p6_eval.py` both do
`from cpt_bpe import BpeCodec`, and `train/cpt_bpe.py` was NOT embedded. The
arms would have trained on Kaggle, burned their GPU hours, and then the
generation read - the source of G1's PRIMARY metric - would have died with
ModuleNotFoundError. The gate said PASS because it checked hashes and flags
and never checked whether the embedded set was import-CLOSED.

So the closure check was added. A gate that cannot be shown to FAIL is not a
gate. This file takes the REAL notebook, punches holes in it, and proves the
checker rejects each one.

    python scripts/p6_push_check_selftest.py

Cases:
  C1  the unmodified notebook PASSES (the control: the gate is not just
      always-fail)
  C2  drop train/cpt_bpe.py from the notebook -> FAIL (the original bug)
  C3  drop train/ckpt_utils.py -> FAIL (a transitive dependency)
  C4  drop eval/batchgen.py -> FAIL (a transitive dependency)
  C5  change one byte of one embedded source -> FAIL (the hash check still
      works)
  C6  point the arm ladder at a different lambda -> FAIL (the arms check
      still works)
  C7  declare a NOTEBOOK slug in dataset_sources -> FAIL (the namespace
      check works - a dataset slug owned by a notebook cannot be mounted)
  C8  a title that does not slugify to the declared id -> FAIL (Kaggle
      derives the slug from the title; the id field is only a declaration
      and a wrong one is silently ignored)
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "p6_push_check.py"
NB = ROOT / "kaggle" / "push_p6" / "p6_ul.ipynb"
META = ROOT / "kaggle" / "push_p6" / "kernel-metadata.json"

FAILS: list[str] = []


def run_checker(nb: Path, meta: Path, prereg: Path) -> tuple[int, str]:
    env = dict(os.environ)
    env["P6_NOTEBOOK"] = str(nb)
    env["P6_META"] = str(meta)
    env["P6_PREREG"] = str(prereg)
    r = subprocess.run([sys.executable, str(CHECKER)], capture_output=True,
                       text=True, env=env)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def drop_source(nb_obj: dict, dst: str) -> dict:
    """Remove the %%writefile cell that writes `dst`."""
    out = copy.deepcopy(nb_obj)
    keep = []
    for cell in out["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if src.startswith(f"%%writefile /kaggle/working/dflite/{dst}\n"):
                continue
        keep.append(cell)
    out["cells"] = keep
    return out


def main() -> None:
    if not NB.exists():
        print(f"MISSING {NB} - run scripts/build_p6_kernel.py first")
        sys.exit(1)
    base = json.loads(NB.read_text(encoding="utf-8"))
    meta_obj = json.loads(META.read_text(encoding="utf-8"))
    prereg = ROOT / "P6_PREREG.json"

    tmp = Path(tempfile.mkdtemp(prefix="p6_push_selftest_"))
    try:
        # ---- C1: the control - the real notebook must PASS ------------
        rc, out = run_checker(NB, META, prereg)
        if rc != 0:
            FAILS.append("C1")
            print(f"C1 unmodified notebook passes          : FAIL rc={rc}")
            print("   " + "\n   ".join(out.strip().splitlines()[-6:]))
        else:
            print(f"C1 unmodified notebook passes          : PASS")

        # ---- C2/C3/C4: each hole must be caught ------------------------
        for case, dst in (
            ("C2", "train/cpt_bpe.py"),       # the original bug
            ("C3", "train/ckpt_utils.py"),    # transitive
            ("C4", "eval/batchgen.py"),       # transitive
        ):
            nb2 = tmp / f"{case}.ipynb"
            nb2.write_text(json.dumps(drop_source(base, dst), indent=1),
                           encoding="utf-8")
            m2 = tmp / f"{case}.json"
            m2.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
            rc, out = run_checker(nb2, m2, prereg)
            caught = rc != 0
            # and it must be caught FOR THE RIGHT REASON
            low = out.lower()
            right = "not embedded" in low and "modulenotfounderror" in low
            if caught and right:
                print(f"{case} dropping {dst:20s}       : PASS (caught)")
            else:
                FAILS.append(case)
                print(f"{case} dropping {dst:20s}       : FAIL "
                      f"(rc={rc}, right_reason={right})")
                print("   " + "\n   ".join(out.strip().splitlines()[-6:]))

        # ---- C5: a one-byte change must still be caught ----------------
        nb2 = tmp / "C5.ipynb"
        obj = copy.deepcopy(base)
        for cell in obj["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                if src.startswith("%%writefile /kaggle/working/dflite/model/gpt.py\n"):
                    cell["source"] = (src + "# tampered\n").splitlines(
                        keepends=True)
                    break
        nb2.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        m2 = tmp / "C5.json"
        m2.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        rc, out = run_checker(nb2, m2, prereg)
        if rc != 0 and "notebook" in out and "repo" in out:
            print(f"C5 a one-byte tamper is caught           : PASS")
        else:
            FAILS.append("C5")
            print(f"C5 a one-byte tamper is caught           : FAIL rc={rc}")

        # ---- C6: a changed arm ladder must still be caught ------------
        nb2 = tmp / "C6.ipynb"
        obj = copy.deepcopy(base)
        tampered = False
        for cell in obj["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                if "ARMS = [(" in src:
                    # the builder emits repr(), so the tuples are single-quoted
                    for old, new in (("'A1', 16.0, 8", "'A1', 32.0, 8"),
                                     ('"A1", 16.0, 8', '"A1", 32.0, 8')):
                        if old in src:
                            src = src.replace(old, new)
                            tampered = True
                            break
                    cell["source"] = src.splitlines(keepends=True)
                    break
        if not tampered:
            FAILS.append("C6")
            print("C6 a changed arm ladder is caught        : FAIL "
                  "(could not find the ARMS tuple to tamper with)")
        nb2.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        m2 = tmp / "C6.json"
        m2.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        rc, out = run_checker(nb2, m2, prereg)
        if rc != 0 and "arms" in out:
            print(f"C6 a changed arm ladder is caught        : PASS")
        else:
            FAILS.append("C6")
            print(f"C6 a changed arm ladder is caught        : FAIL rc={rc}")

        # ---- C7: a NOTEBOOK slug in dataset_sources must be caught ------
        #
        # This is the mistake that cost two 3 GB uploads.
        # `karthikeyanv2k/lm44m-pretrain-data` is the Phase-2 corpus-building
        # NOTEBOOK. The P6 kernel declared it in `dataset_sources`, which is
        # the wrong namespace, and Kaggle refuses to create a dataset with a
        # slug a notebook already owns - reporting it as a TITLE collision.
        nb2 = tmp / "C7.ipynb"
        nb2.write_text(json.dumps(base, indent=1), encoding="utf-8")
        m2 = tmp / "C7.json"
        obj2 = copy.deepcopy(meta_obj)
        srcs2 = list(obj2.get("dataset_sources") or [])
        srcs2[0] = "karthikeyanv2k/lm44m-pretrain-data"   # the NOTEBOOK
        obj2["dataset_sources"] = srcs2
        m2.write_text(json.dumps(obj2, indent=2), encoding="utf-8")
        rc, out = run_checker(nb2, m2, prereg)
        low = out.lower()
        if rc != 0 and "notebook" in low:
            print(f"C7 a notebook slug as a dataset is caught : PASS")
        else:
            FAILS.append("C7")
            print(f"C7 a notebook slug as a dataset is caught : FAIL rc={rc}")
            print("   " + "\n   ".join(out.strip().splitlines()[-6:]))

        # ---- C8: a TITLE that does not resolve to the declared id ------
        #
        # Kaggle DERIVES THE SLUG FROM THE TITLE. The `id` field is a
        # declaration and a wrong one is silently ignored - the first push
        # of this very kernel declared `karthikeyanv2k/p6-ul` and created
        # `karthikeyanv2k/p6-anti-repetition-penalty`, with Kaggle only
        # warning in one line of stdout.
        nb2 = tmp / "C8.ipynb"
        nb2.write_text(json.dumps(base, indent=1), encoding="utf-8")
        m2 = tmp / "C8.json"
        obj2 = copy.deepcopy(meta_obj)
        obj2["id"] = "karthikeyanv2k/p6-ul"      # the WRONG declaration
        m2.write_text(json.dumps(obj2, indent=2), encoding="utf-8")
        rc, out = run_checker(nb2, m2, prereg)
        low = out.lower()
        if rc != 0 and ("slugif" in low or "resolve" in low):
            print(f"C8 a title that does not match the id    : PASS")
        else:
            FAILS.append("C8")
            print(f"C8 a title that does not match the id    : FAIL rc={rc}")
            print("   " + "\n   ".join(out.strip().splitlines()[-6:]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if FAILS:
        print(f"\nP6 PUSH CHECK SELFTEST FAILED ({', '.join(FAILS)})")
        sys.exit(1)
    print(f"\nP6 PUSH CHECK SELFTEST PASS ({8 - len(FAILS)} of 8 cases)")


if __name__ == "__main__":
    main()
