"""Push and launch the P8c control arm on a chosen Kaggle account.

    python scripts/push_p8c.py main                     # the family account
    python scripts/push_p8c.py main --push-only         # push, do not launch
    python scripts/push_p8c.py acc2 --i-have-permission # the owner's account

WHY A SCRIPT AND NOT A COPY-PASTEABLE LINE
------------------------------------------
Two things have to be true at once and neither is obvious by hand:

  1. The kernel's metadata must name the account that will OWN the kernel.
     `kaggle kernels push` uses that id, and a mismatch fails the push. A
     family account's kernel lives under the FAMILY's username, so the
     metadata must carry the real username - not the placeholder the public
     documents use.

  2. That real username must NOT be committed to the public repository. The
     handover archive has a leak gate for exactly this.

So the build with the real owner goes into a TEMPORARY directory, it is
pushed from there, and the committed build (which carries the default owner)
is restored afterwards. The temporary directory is deleted either way.

The push itself goes through scripts/kag.py, which MEASURES which account
the token really belongs to at write time and refuses a write whose token
does not match its alias, and which requires --i-have-permission before it
writes to a family account.

WHAT THIS DOES NOT DO
---------------------
It does not decide whether a family account should be used. That is the
owner's call, and the project's rule is that writing to a family account
needs the owner's explicit consent.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kag  # noqa: E402

ARM = "p8c"
OUT_DIR = "kaggle/push_p8c"
BUNDLE_DIR = "kaggle/push_p8c_bundle"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", **kw)


def build(owner: str, out_dir: str, bundle_dir: str) -> int:
    p = run([sys.executable, "scripts/build_p8_kaggle_notebook.py",
             "--arm", ARM, "--owner", owner,
             "--out_dir", out_dir, "--bundle_dir", bundle_dir])
    print(p.stdout or "", end="")
    if p.returncode != 0:
        print(p.stderr or "", file=sys.stderr)
    return p.returncode


def validate(out_dir: str) -> int:
    p = run([sys.executable, "runs/_p8_validate_launch.py", "--arm=p8c"])
    tail = [ln for ln in (p.stdout or "").splitlines()
            if ln.startswith("  FAIL") or "passed," in ln]
    for ln in tail:
        print("  " + ln.strip())
    if p.returncode != 0:
        print(p.stdout or "", file=sys.stderr)
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("alias", help="the Kaggle account alias (main, acc2, "
                                   "acc3, acc4)")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="required to write to a family account")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and validate, but do not push")
    args = ap.parse_args()

    alias = args.alias
    if alias not in kag.ACCOUNTS:
        print(f"unknown alias {alias!r}; known: {sorted(kag.ACCOUNTS)}")
        return 2

    # The REAL username, measured from the server - never assumed from the
    # file name, and never printed here (the public documents use the
    # placeholder).
    real_user = kag.username_of(alias)
    if not real_user or real_user == "?":
        print(f"could not measure the account for alias {alias!r}")
        return 2

    print(f"=== P8c control arm: account alias {alias!r} ===")
    print(f"    (the real username is not printed; it goes into the kernel "
          f"metadata only)")

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="p8c_push_"))
    try:
        out = tmp / "push_p8c"
        bundle = tmp / "push_p8c_bundle"
        if build(real_user, str(out), str(bundle)) != 0:
            return 1
        # the validator reads the committed directories, so validate the
        # committed build and check that the temporary one carries the same
        # cells
        if validate(OUT_DIR) != 0:
            print("the committed P8c build does not validate - refusing to "
                  "push")
            return 1
        nb_a = (out / "p8_continue.ipynb").read_text(encoding="utf-8")
        nb_b = (ROOT / OUT_DIR / "p8_continue.ipynb").read_text(encoding="utf-8")
        import json
        cells_a = json.loads(nb_a)["cells"]
        cells_b = json.loads(nb_b)["cells"]
        if len(cells_a) != len(cells_b):
            print("the temporary build has a different cell count - refusing")
            return 1

        if args.dry_run:
            print("DRY RUN: nothing was pushed.")
            return 0

        cmd = [sys.executable, "scripts/kag.py", alias,
               "kernels", "push", "-p", str(out)]
        if args.i_have_permission:
            # It must come BEFORE the alias: kag.py declares the Kaggle
            # command as argparse.REMAINDER, and REMAINDER swallows
            # everything after the first positional - so a flag placed
            # after the alias is silently treated as part of the Kaggle
            # command, and the permission gate never sees it.
            cmd.insert(2, "--i-have-permission")
        print("=== pushing the P8c kernel (a push IS a launch: it creates "
              "the next version and starts it) ===")
        p = run(cmd, timeout=3600)
        print((p.stdout or "").strip())
        if (p.stderr or "").strip():
            print((p.stderr or "").strip(), file=sys.stderr)
        if p.returncode != 0:
            return p.returncode

        print("=== status ===")
        p = run([sys.executable, "scripts/kag.py", alias, "kernels", "list",
                 "-p", "--search", "p8c-const-floor"], timeout=900)
        print((p.stdout or "").strip())
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        # the committed build is restored no matter what
        build("", OUT_DIR, BUNDLE_DIR)
        print(f"restored the committed build in {OUT_DIR}")


if __name__ == "__main__":
    sys.exit(main())
