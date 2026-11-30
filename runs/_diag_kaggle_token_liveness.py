"""IS EACH TOKEN LIVE OR REVOKED?  (read-only)

    python runs/_diag_kaggle_token_liveness.py

WHY THIS FILE EXISTS
====================
The project believed that the two family tokens (acc3, acc4) had been
REVOKED. That belief rested on `runs/_fresh_check_token.py`, which asks the
Kaggle CLI whether a token still authenticates.

That check is VOID, and this file is the proof. It reports "the token NO
LONGER AUTHENTICATES -> revoked" for the project's OWN token - a token that
this script's own control call shows is live. The reason is the CLI bug
documented in PAPER.md 7.1g: the CLI's introspection requires a response
field (`active`) that the server omits for OAuth-issued tokens, so the CLI
calls a perfectly good token "expired" and every command fails with
"Authentication required".

A revoked token and an un-revocable CLI look identical from inside that
check. This file therefore does NOT ask the CLI. It asks the SERVER, with
two independent signals per token:

  1. POST /api/v1/oauth2/introspect  -> who does the token belong to?
  2. GET  /api/v1/datasets/list       -> does it still AUTHORISE anything?

Signal 2 is the liveness oracle, and it is calibrated by `main`, which is
known to be live.

READ-ONLY: it only reads. It never prints a token.
"""
from __future__ import annotations

import json
import pathlib
import sys
import urllib.error
import urllib.request

KD = pathlib.Path.home() / ".kaggle"
FILES = [("main", "access_token"), ("acc2", "access_token.acc2"),
         ("acc1", "access_token.acc1"), ("acc3", "access_token.acc3"),
         ("acc4", "access_token.acc4")]
UA = {"User-Agent": "kaggle-api/2.2.5", "X-Kaggle-ApiVersion": "2.2.5"}


def _get(url: str, tok: str) -> tuple[int, str]:
    req = urllib.request.Request(
        url, method="GET", headers={**UA, "Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def _introspect(tok: str) -> tuple[int, dict]:
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/oauth2/introspect",
        data=json.dumps({"token": tok}).encode("utf-8"), method="POST",
        headers={**UA, "Content-Type": "application/json",
                 "Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            code, txt = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        code, txt = e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, {"error": f"{type(e).__name__}: {e}"}
    try:
        return code, json.loads(txt)
    except Exception:
        return code, {"raw": txt[:200]}


def main() -> int:
    print("=" * 100)
    print("TOKEN LIVENESS - measured against the SERVER, not against the CLI")
    print("=" * 100)
    rows = []
    for alias, fname in FILES:
        p = KD / fname
        if not p.exists():
            print(f"{alias:6s} {fname:22s} MISSING")
            continue
        tok = p.read_text(encoding="utf-8").strip()
        code, j = _introspect(tok)
        user = j.get("username") or ""
        has_active = "active" in j
        active = j.get("active")
        dcode, dtxt = _get("https://www.kaggle.com/api/v1/datasets/list"
                           "?page=1&pageSize=1", tok)
        rows.append((alias, fname, code, user, has_active, active, dcode))
        print(f"{alias:6s} {fname:22s}")
        print(f"       introspect      HTTP {code}  username={user!r}  "
              f"'active' field present: {has_active}  value={active!r}")
        print(f"       datasets/list   HTTP {dcode}  "
              f"{'(the token still AUTHORISES)' if dcode == 200 else dtxt[:80]}")
    print()
    print("=" * 100)
    print("VERDICT")
    print("=" * 100)
    live = [r for r in rows if r[6] == 200]
    dead = [r for r in rows if r[6] in (401, 403)]
    for alias, fname, code, user, ha, active, dcode in rows:
        if dcode == 200:
            state = "LIVE"
        elif dcode in (401, 403):
            state = "REVOKED/REFUSED"
        else:
            state = f"UNKNOWN (HTTP {dcode})"
        print(f"  {alias:6s} -> {state:18s} belongs to {user or '(unknown)'}")
    print()
    print(f"live: {[r[0] for r in live]}   refused: {[r[0] for r in dead]}")
    print()
    print("The CLI cannot tell these apart (PAPER.md 7.1g): it calls every")
    print("OAuth-issued token 'expired' because the introspect response omits")
    print("the 'active' field it requires. Only the datasets/list status does.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
