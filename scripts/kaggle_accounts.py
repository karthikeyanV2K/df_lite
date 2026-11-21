"""Read-only identity + quota probe for each local Kaggle access-token file.

WHY THIS SCRIPT LOOKS THE WAY IT DOES (2026-11-18 correction)
------------------------------------------------------------
Kaggle CLI 2.2.5 does NOT read the access token from KAGGLE_CONFIG_DIR. Its
token lookup is, in order:

  1. KAGGLE_API_TOKEN   (environment; the token itself OR a path to a file)
  2. ~/.kaggle/access_token          (fixed path)
  3. ~/.kaggle/access_token.txt      (fixed path)

So the earlier probe -- copy one token into a temp dir and set
KAGGLE_CONFIG_DIR -- silently used the DEFAULT token for every file and
reported "all four tokens are one account". That was wrong. A bogus-token
negative control exposed it: the bogus token was "accepted" because the CLI
never looked at it.

This script sets KAGGLE_API_TOKEN explicitly per probe and runs a negative
control FIRST. Identity comes from `kaggle config view`, whose `username` the
CLI resolves from the token itself (introspect_token), not from any local
config. Token values are never printed.

Nothing is pushed, downloaded, created or deleted.
"""

from __future__ import annotations

import hashlib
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
    env["KAGGLE_API_TOKEN"] = token          # the ONLY mechanism 2.2.5 honours
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("KAGGLE_CONFIG_DIR", None)       # irrelevant to token auth
    env.pop("KAGGLE_KEY", None)
    env.pop("KAGGLE_USERNAME", None)
    try:
        p = subprocess.run([PY, "-m", "kaggle", *args], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           env=env, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "<timeout>"


def username_of(out: str) -> str:
    m = re.search(r"username:\s*(\S+)", out)
    return m.group(1) if m else ""


def quota_of(out: str) -> str:
    for line in out.splitlines():
        s = " ".join(line.split())
        if s.startswith("GPU "):
            return s
    return ""


def refs_of(out: str, limit: int = 200) -> list[str]:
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


def main() -> None:
    files = sorted(KAGGLE_DIR.glob("access_token*"))
    tokens: dict[str, list[Path]] = {}
    for f in files:
        tok = f.read_text(encoding="utf-8").strip()
        tokens.setdefault(tok, []).append(f)

    # ---- negative control: a bogus token MUST fail before we trust anything ----
    rc, out = run_cli(BOGUS, ["quota"])
    if rc == 0:
        raise SystemExit("CONTROL FAILED: a bogus token was accepted; "
                         "per-token isolation is broken, refusing to report.")
    print(f"control: bogus token rejected (rc={rc}) -- isolation OK\n")

    print(f"{'token file(s)':44s} {'account':24s} {'gpu quota':58s} kernels datasets")
    print("-" * 150)
    for tok, paths in tokens.items():
        names = ", ".join(p.name for p in paths)
        digest = hashlib.sha256(tok.encode()).hexdigest()[:12]

        rc_u, out_u = run_cli(tok, ["config", "view"])
        user = username_of(out_u) if rc_u == 0 else f"<config rc={rc_u}>"

        rc_q, out_q = run_cli(tok, ["quota"])
        quota = quota_of(out_q) if rc_q == 0 else f"<quota rc={rc_q}>"

        rc_k, out_k = run_cli(tok, ["kernels", "list", "-m",
                                    "--page-size", "50", "-v"])
        krefs = refs_of(out_k) if rc_k == 0 else []

        rc_d, out_d = run_cli(tok, ["datasets", "list", "-m",
                                    "--page-size", "50", "-v"])
        drefs = refs_of(out_d) if rc_d == 0 else []

        print(f"{names:44s} {user:24s} {quota:58s} {len(krefs):7d} {len(drefs):8d}")
        print(f"{'':46s}sha256(token) {digest}...")
        if krefs:
            print(f"{'':46s}own kernels ({len(krefs)}): {krefs[:3]}")
        if drefs:
            print(f"{'':46s}own datasets ({len(drefs)}): {drefs[:3]}")

    print("\n(token values are never printed; only the account each one "
          "authenticates as)")


if __name__ == "__main__":
    main()
