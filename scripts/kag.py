"""Use one Kaggle account at a time, safely.

WHY THIS EXISTS
---------------
There are four Kaggle accounts on this machine, and the Kaggle CLI (2.2.5)
does NOT give you a way to switch between them by pointing it at a different
config directory. Its token lookup is, in order:

    1. KAGGLE_API_TOKEN      (env var: the token itself OR a path to a file)
    2. ~/.kaggle/access_token
    3. ~/.kaggle/access_token.txt

so an "isolated config dir" probe silently authenticates as the DEFAULT
account every single time. That mistake was made once in this project and it
produced a false claim in a preregistration that later had to be retracted
(see KAGGLE_ACCOUNTS.md). The only reliable isolation is to set
KAGGLE_API_TOKEN explicitly, per command.

WHAT THIS DOES
--------------
    python scripts/kag.py accounts
        list the four accounts: username, GPU quota, owners

    python scripts/kag.py quota
        the quota of every account, one after another

    python scripts/kag.py <account> <kaggle args...>
        run any Kaggle command as that account, e.g.

            python scripts/kag.py main kernels list
            python scripts/kag.py main kernels push -p kaggle/push_p6
            python scripts/kag.py acc1 kernels list

Account names: main (karthikeyanv2k), acc1 (family-acc1),
acc3 (family-acc3), acc4 (family-acc4).

THE RULE THIS ENFORCES
-----------------------
Three of the four accounts belong to family members, and their quota and
data are theirs. Reading is always allowed. WRITING (push, create, delete,
update, submit) to a family account requires --i-have-permission, because
using someone's account for someone else's project is their decision, not a
technicality. The main project account has no such gate.

THE CLI BUG THIS FILE WORKS AROUND (measured 2026-11-30)
--------------------------------------------------------
Kaggle CLI 2.2.5 refuses EVERY command with "Authentication required" on a
machine whose token is LIVE. The cause is in the client's own code:

    kaggle/api/kaggle_api_extended.py:1610
        if not response.active or not response.username:
            return None

The introspection response OMITTS the "active" field, and the response type
defaults it to False (kagglesdk/security/types/oauth_service.py:379), so a
missing field is indistinguishable from an expired token. The client then
falls through to its LEGACY path, which needs both "username" and "key" in
its config - and there is no kaggle.json on this machine, so the fallback
fails too and the CLI gives up.

The repair: give the child process a config directory containing a
kaggle.json with the account's username and key, so the legacy path is
reachable. The token stays in a FILE (deleted immediately after the command)
and never enters the environment, which is the invariant this file has always
kept.

WHAT THIS DOES NOT FIX
-----------------------
The kernels API refuses this token outright (HTTP 401 "Unauthenticated" on
every auth shape, and 403 "Permission 'kernels.get' was denied" on the
internal services), while the DATASETS API works. So after this repair the
dataset commands work and the kernel commands still do not. That is a Kaggle
permission, not a credential problem - see PAPER.md 7.1g.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

HOME = Path(os.environ.get("USERPROFILE", str(Path.home())))
KD = HOME / ".kaggle"

# alias -> (token file, username, owner)
ACCOUNTS: dict[str, tuple[str, str, str]] = {
    "main": ("access_token", "karthikeyanv2k", "the author (project owner)"),
    "karthikeyanv2k": ("access_token", "karthikeyanv2k", "the author (project owner)"),
    "acc2": ("access_token.acc2", "karthikeyanv2k", "the author (project owner)"),
    "acc1": ("access_token.acc1", "family-acc1", "a family member"),
    "family-acc1": ("access_token.acc1", "family-acc1", "a family member"),
    "acc3": ("access_token.acc3", "family-acc3", "a family member"),
    "family-acc3": ("access_token.acc3", "family-acc3", "a family member"),
    "acc4": ("access_token.acc4", "family-acc4", "a family member"),
    "family-acc4": ("access_token.acc4", "family-acc4", "a family member"),
}

# the four DISTINCT accounts, in the order the audit lists them
DISTINCT = ["main", "acc1", "acc3", "acc4"]

# commands that CHANGE something on the account. "download" is a read and is
# deliberately not in this list.
WRITE_WORDS = {"push", "create", "delete", "update", "submit", "init",
               "upload"}


def token_path(alias: str) -> Path:
    if alias not in ACCOUNTS:
        raise SystemExit(f"unknown account '{alias}'. Known: "
                         f"{', '.join(sorted(set(ACCOUNTS)))}")
    p = KD / ACCOUNTS[alias][0]
    if not p.exists():
        raise SystemExit(f"token file missing: {p}")
    return p


def run_as(alias: str, args: list[str], check: bool = True) -> int:
    """Run `python -m kaggle <args>` as the given account."""
    env, tmpdir = _child_env(alias)
    try:
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [sys.executable, "-m", "kaggle"] + args
        p = subprocess.run(cmd, env=env)
    finally:
        # the token file must not outlive the command
        shutil.rmtree(tmpdir, ignore_errors=True)
    if check and p.returncode != 0:
        print(f"\n(command exited {p.returncode})", file=sys.stderr)
    return p.returncode


def _child_env(alias: str) -> tuple[dict[str, str], str]:
    """Build the child's environment, and the temp config dir to clean up.

    Two separate credentials are involved and they must not be confused:

      * `KAGGLE_API_TOKEN` = the PATH to the account's token file. The HTTP
        client prefers this and sends it as `Authorization: Bearer`, so it is
        what actually decides WHICH ACCOUNT the server sees.
      * `KAGGLE_CONFIG_DIR` = a temp directory holding a `kaggle.json` with
        the account's username and key. This exists only to make the CLI's
        legacy authentication path reachable (see the module docstring); it
        does not decide the account, because the bearer token wins.

    The token therefore never enters the environment, and the temp directory
    is removed as soon as the command returns.
    """
    tp = token_path(alias)
    username = ACCOUNTS[alias][1]
    token = tp.read_text(encoding="utf-8").strip()

    tmpdir = tempfile.mkdtemp(prefix="kaggle_cfg_")
    (Path(tmpdir) / "kaggle.json").write_text(
        json.dumps({"username": username, "key": token}), encoding="utf-8")

    env = dict(os.environ)
    # the PATH to the token file, never the token string itself: the token
    # then appears neither in the environment dump nor in the shell history
    env["KAGGLE_API_TOKEN"] = str(tp)
    env["KAGGLE_CONFIG_DIR"] = tmpdir
    # these would OVERRIDE the per-account config, so they must not be
    # inherited from the parent shell
    env.pop("KAGGLE_KEY", None)
    env.pop("KAGGLE_USERNAME", None)
    env.pop("KAGGLE_TOKEN", None)
    return env, tmpdir


def introspect(alias: str) -> tuple[int, str, str]:
    """Ask Kaggle WHICH account a token belongs to. Read-only.

    Returns (http_status, username, scope). This is the measurement that
    proves the accounts are isolated - it does not assume that the token
    file named 'acc1' is account 1.
    """
    tok = token_path(alias).read_text(encoding="utf-8").strip()
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/oauth2/introspect",
        data=json.dumps({"token": tok}).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {tok}",
                 "User-Agent": "kaggle-api/2.2.5"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            code, txt = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        code, txt = e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}", ""
    try:
        j = json.loads(txt)
    except Exception:
        return code, "", ""
    return code, j.get("username") or "", j.get("scope") or ""


def username_of(alias: str) -> str:
    env, tmpdir = _child_env(alias)
    try:
        p = subprocess.run([sys.executable, "-m", "kaggle", "config", "view"],
                           env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    m = re.search(r"username:\s*(\S+)", p.stdout or "")
    return m.group(1) if m else "?"


def quota_of(alias: str) -> str:
    env, tmpdir = _child_env(alias)
    try:
        p = subprocess.run([sys.executable, "-m", "kaggle", "quota"], env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if p.returncode != 0:
        return "?"
    for line in (p.stdout or "").splitlines():
        s = " ".join(line.split())
        if s.startswith("GPU "):
            parts = s.split()
            return f"{parts[1]} used / {parts[2]} left of {parts[3]}"
    return "?"


def main() -> None:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("args", nargs=argparse.REMAINDER,
                    help="the account and the Kaggle command")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="required for WRITE commands on a family account")
    known = ap.add_argument_group("sub-commands")
    known.add_argument("--accounts", action="store_true",
                       help="list the four accounts and their quota")
    known.add_argument("--quota", action="store_true",
                       help="the quota of every account")
    known.add_argument("--verify", action="store_true",
                       help="ask Kaggle which account each token really is")
    args = ap.parse_args()

    if args.verify:
        print(f"{'alias':7s} {'file':24s} {'HTTP':>5s}  {'username the SERVER says':30s} scope")
        print("-" * 100)
        ok = True
        for a in DISTINCT + ["acc2"]:
            file, _user, _owner = ACCOUNTS[a]
            code, user, scope = introspect(a)
            mark = "" if (code == 200 and user) else "   <-- PROBLEM"
            if mark:
                ok = False
            print(f"{a:7s} {file:24s} {code:>5d}  {user or '(none)':30s} "
                  f"{scope}{mark}")
        print()
        if ok:
            print("Every token answered HTTP 200 with a username.")
        else:
            print("At least one token did not. Do NOT assume the file name")
            print("matches the account - read the server's answer.")
        return

    if args.accounts:
        print(f"{'alias':7s} {'username':22s} {'GPU quota':28s} owner")
        print("-" * 86)
        for a in DISTINCT:
            file, user, owner = ACCOUNTS[a]
            print(f"{a:7s} {username_of(a):22s} {quota_of(a):28s} {owner}")
            print(f"        token file: {KD / file}")
        print("\nUse one account per command:")
        print("  python scripts/kag.py main kernels list")
        print("  python scripts/kag.py acc1 kernels list")
        return

    if args.quota:
        for a in DISTINCT:
            print(f"{a:7s} {ACCOUNTS[a][1]:22s} {quota_of(a)}")
        return

    rest = [a for a in args.args if a != "--"]
    if not rest:
        ap.error("give an account and a command, e.g. "
                 "`python scripts/kag.py main kernels list`")
    alias, cmd = rest[0], rest[1:]
    if alias not in ACCOUNTS:
        raise SystemExit(f"unknown account '{alias}'. Known: "
                         f"{', '.join(DISTINCT)} (or the full usernames)")
    if not cmd:
        raise SystemExit("no Kaggle command given")

    is_write = any(c.lower() in WRITE_WORDS for c in cmd)
    owner = ACCOUNTS[alias][2]
    if is_write and owner != "the author (project owner)":
        if not args.i_have_permission:
            raise SystemExit(
                f"'{alias}' is {ACCOUNTS[alias][1]}, which belongs to {owner}.\n"
                f"Writing to it with someone else's project is their owner's\n"
                f"decision. If they have agreed, re-run with "
                f"--i-have-permission.\n"
                f"(reading is always allowed)")
        print(f"NOTE: acting as {ACCOUNTS[alias][1]} ({owner}) with "
              f"explicit permission.")

    # The banner goes to stdout: on Windows, PowerShell renders anything on
    # stderr as a red error message, which would make a successful command
    # look like a failure to whoever inherits this.
    print(f"[kag] account {alias} ({ACCOUNTS[alias][1]}) "
          f"token={KD / ACCOUNTS[alias][0]}")
    sys.exit(run_as(alias, cmd))


if __name__ == "__main__":
    main()
