"""Focused check of one or more Kaggle access-token files.

For each requested file this prints:
  1. does the file exist on disk,
  2. which ACCOUNT it authenticates as (resolved by the CLI from the token),
  3. that account's GPU quota,
  4. a few of that account's own kernels/datasets (read-only).

IMPORTANT (2026-11-18 correction): Kaggle CLI 2.2.5 does NOT read the token
from KAGGLE_CONFIG_DIR. It reads KAGGLE_API_TOKEN (env), then the fixed
~/.kaggle/access_token, then ~/.kaggle/access_token.txt. A temp-config-dir
probe therefore uses the DEFAULT token no matter which file you "select".
This script sets KAGGLE_API_TOKEN per file and rejects a bogus token first.

Usage:
    python scripts/check_kaggle_token.py access_token.acc3 access_token.acc4
    python scripts/check_kaggle_token.py            # checks every token file
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

KAGGLE_DIR = Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".kaggle"
PY = sys.executable
BOGUS = "KGAT_" + "0" * 32


def run_cli(token: str, args: list[str], timeout: int = 180) -> tuple[int, str]:
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = token
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("KAGGLE_CONFIG_DIR", None)
    env.pop("KAGGLE_KEY", None)
    env.pop("KAGGLE_USERNAME", None)
    try:
        p = subprocess.run([PY, "-m", "kaggle", *args], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           env=env, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "<timeout>"


def refs_of(out: str, limit: int = 2) -> list[str]:
    refs: list[str] = []
    for line in out.splitlines():
        s = line.strip()
        if not s or "," not in s:
            continue
        first = s.split(",")[0].strip()
        if first.lower() in ("ref", "id", "title", "name"):
            continue
        if "/" in first:
            refs.append(first)
        if len(refs) >= limit:
            break
    return refs


def username_of(out: str) -> str:
    m = re.search(r"username:\s*(\S+)", out)
    return m.group(1) if m else ""


def check(name: str) -> None:
    path = KAGGLE_DIR / name
    print(f"\n===== {name} =====")
    if not path.exists():
        print("  file present : NO")
        return
    tok = path.read_text(encoding="utf-8").strip()
    print(f"  file present : YES  ({path.stat().st_size} bytes)")
    if not tok:
        print("  token valid  : NO  (empty file)")
        return

    rc_u, out_u = run_cli(tok, ["config", "view"])
    user = username_of(out_u) if rc_u == 0 else ""
    print(f"  token valid  : {'YES' if user else 'NO  (CLI rc=' + str(rc_u) + ')'}")
    print(f"  account      : {user or '<unknown>'}")

    rc_q, out_q = run_cli(tok, ["quota"])
    if rc_q == 0:
        for line in out_q.splitlines():
            if line.strip().startswith("GPU"):
                print(f"  gpu quota    : {' '.join(line.split())}")
                break

    rc_k, out_k = run_cli(tok, ["kernels", "list", "-m",
                                "--page-size", "20", "-v"])
    krefs = refs_of(out_k) if rc_k == 0 else []
    rc_d, out_d = run_cli(tok, ["datasets", "list", "-m",
                                "--page-size", "20", "-v"])
    drefs = refs_of(out_d) if rc_d == 0 else []
    print(f"  own kernels  : {krefs}")
    print(f"  own datasets : {drefs}")


def main() -> None:
    names = sys.argv[1:] or sorted(p.name for p in KAGGLE_DIR.glob("access_token*"))
    print("checking Kaggle token files (read-only; no token value is printed)")

    rc, _ = run_cli(BOGUS, ["quota"])
    if rc == 0:
        raise SystemExit("CONTROL FAILED: a bogus token was accepted; "
                         "refusing to report per-token results.")
    print(f"control: bogus token rejected (rc={rc}) -- isolation OK\n")

    for n in names:
        check(n)


if __name__ == "__main__":
    main()
