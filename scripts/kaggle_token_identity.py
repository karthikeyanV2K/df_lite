"""Definitive per-token identity test for Kaggle CLI 2.2.5.

Why the previous test was wrong: CLI 2.2.5 does NOT use KAGGLE_CONFIG_DIR for
token auth. It reads, in order:
  1. KAGGLE_API_TOKEN (env; either the token or a path to a token file)
  2. ~/.kaggle/access_token (fixed path)
  3. ~/.kaggle/access_token.txt
So every "isolated config dir" probe silently used the same default file. The
negative control caught it.

This script sets KAGGLE_API_TOKEN explicitly per probe. The CLI resolves the
username from the token itself (`_introspect_token` -> security.oauth_client
.introspect_token), so `kaggle config view` prints the TRUE account behind each
string. A bogus token must fail; that is asserted before any real probe.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

HOME = Path(os.environ.get("USERPROFILE", str(Path.home())))
KD = HOME / ".kaggle"
PY = sys.executable
PRIVATE_KERNEL = "karthikeyanv2k/p2-arms"
PRIVATE_DATASET = "karthikeyanv2k/p2-common-readset"
BOGUS = "KGAT_" + "0" * 32


def run(cmd: list[str], token: str, timeout: int = 240) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = token
    env["PYTHONIOENCODING"] = "utf-8"
    # make sure nothing else can inject a token
    env.pop("KAGGLE_CONFIG_DIR", None)
    env.pop("KAGGLE_KEY", None)
    env.pop("KAGGLE_USERNAME", None)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=timeout)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def username_of(out: str) -> str:
    m = re.search(r"username:\s*(\S+)", out)
    return m.group(1) if m else ""


def quota_of(out: str) -> str:
    keep = []
    for line in out.splitlines():
        s = " ".join(line.split())
        if s.startswith("GPU ") or s.startswith("TPU "):
            keep.append(s)
    return " | ".join(keep) if keep else ""


def refs_of(out: str) -> list[str]:
    rows = []
    for line in out.splitlines():
        s = line.strip()
        if not s or "," not in s:
            continue
        first = s.split(",")[0].strip()
        if first.lower() in ("ref", "name", "filename"):
            continue
        if "/" in first:
            rows.append(first)
    return rows


def first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def main() -> None:
    files = sorted(p for p in KD.glob("access_token*") if p.is_file())
    tokens: dict[str, dict] = {}
    for p in files:
        tok = p.read_text(encoding="utf-8", errors="replace").strip()
        digest = hashlib.sha256(tok.encode()).hexdigest()
        entry = tokens.setdefault(digest, {"token": tok, "files": [], "mtime": p.stat().st_mtime})
        entry["files"].append(p.name)

    print("== distinct token strings ==")
    for digest, e in tokens.items():
        print(f"  {digest[:12]}...  {e['files']}")
    print(f"  {len(files)} files -> {len(tokens)} distinct strings\n")

    # ---- negative control first ----
    rc, out, err = run([PY, "-m", "kaggle", "quota"], BOGUS)
    control_ok = rc != 0
    print("== negative control ==")
    print(f"  bogus token -> rc={rc} ({first_line(out) or first_line(err) or 'no output'})")
    print(f"  => {'CONTROL OK (bogus token rejected)' if control_ok else 'CONTROL FAILED'}\n")
    if not control_ok:
        raise SystemExit("isolation is still broken; not trusting any probe")

    print("== per-token probes ==")
    header = f"{'token (files)':34s} {'username':16s} {'GPU used/left':>16s} {'kernels':>8s} {'datasets':>9s} {'private':>9s}"
    print(header)
    print("-" * len(header))
    rows = []
    for digest, e in tokens.items():
        label = ", ".join(e["files"])
        tok = e["token"]

        rc_u, out_u, _ = run([PY, "-m", "kaggle", "config", "view"], tok)
        user = username_of(out_u) if rc_u == 0 else f"ERR(rc={rc_u})"

        rc_q, out_q, _ = run([PY, "-m", "kaggle", "quota"], tok)
        q = quota_of(out_q) if rc_q == 0 else "ERR"
        gpu = q.split("|")[0].strip().replace("GPU ", "") if q else "ERR"

        rc_k, out_k, _ = run(
            [PY, "-m", "kaggle", "kernels", "list", "-m", "--page-size", "200", "-v"], tok)
        krefs = refs_of(out_k) if rc_k == 0 else []

        rc_d, out_d, _ = run(
            [PY, "-m", "kaggle", "datasets", "list", "-m", "--page-size", "200", "-v"], tok)
        drefs = refs_of(out_d) if rc_d == 0 else []

        rc_s, out_s, _ = run(
            [PY, "-m", "kaggle", "kernels", "status", PRIVATE_KERNEL], tok)
        private = "yes" if rc_s == 0 else f"no(rc={rc_s})"

        print(f"{label:34s} {user:16s} {gpu:>16s} {len(krefs):8d} {len(drefs):9d} {private:>9s}")
        rows.append({"token": digest[:12], "files": e["files"], "username": user,
                     "gpu": gpu, "kernels": krefs, "datasets": drefs,
                     "private": private})

    print("\n== detail ==")
    for r in rows:
        print(f"\n-- {r['files']}  (sha {r['token']}) --")
        print(f"  username: {r['username']}")
        print(f"  GPU: {r['gpu']}")
        print(f"  own kernels ({len(r['kernels'])}): {r['kernels'][:5]}")
        print(f"  own datasets ({len(r['datasets'])}): {r['datasets'][:5]}")
        print(f"  can open private kernel {PRIVATE_KERNEL}: {r['private']}")

    print("\n== conclusion ==")
    users = sorted({r["username"] for r in rows})
    if len(users) == 1:
        print(f"  ALL {len(tokens)} token strings authenticate as the SAME account: {users[0]}")
        print("  Different byte strings, one identity: multiple API tokens of one account.")
    else:
        print(f"  {len(users)} DIFFERENT accounts: {users}")
        for u in users:
            fs = [r["files"] for r in rows if r["username"] == u]
            print(f"    {u}: {fs}")


if __name__ == "__main__":
    main()
