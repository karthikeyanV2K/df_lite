"""WHY does the Kaggle CLI say 'Authentication required'?

    python runs/_diag_kaggle_auth.py

READ-ONLY. It only introspects a token and reports what the server says.
It never prints the token itself.

WHAT THIS CHECKS
================
The CLI (kaggle 2.2.5) finds the token at ~/.kaggle/access_token (the
lookup order is KAGGLE_API_TOKEN -> ~/.kaggle/access_token ->
~/.kaggle/access_token.txt, in kagglesdk/kaggle_env.py). If the file
exists and holds a KGAT_ token, the CLI then INTROSPECTS it at

    POST https://www.kaggle.com/api/v1/oauth2/introspect

and if the response says the token is not active, or carries no username,
the CLI prints "Authentication required to call the Kaggle API" and every
command fails. That is the exact symptom observed on 2026-11-30.

So: is the token REVOKED, EXPIRED, or is the file being misread?

EXIT CODE
=========
0 = the token is live (the CLI can authenticate).
1 = the token is NOT usable - the output says which of the three it is.
"""
from __future__ import annotations

import json
import pathlib
import sys
import urllib.error
import urllib.request

TOKEN_FILE = pathlib.Path.home() / ".kaggle" / "access_token"
INTROSPECT = "https://www.kaggle.com/api/v1/oauth2/introspect"


def main() -> int:
    print("=" * 74)
    print("WHY DOES THE KAGGLE CLI SAY 'Authentication required'?")
    print("=" * 74)

    if not TOKEN_FILE.exists():
        print(f"MISSING: {TOKEN_FILE}")
        print("  -> there is no token to test")
        return 1
    raw = TOKEN_FILE.read_text(encoding="utf-8")
    tok = raw.strip()
    print(f"token file : {TOKEN_FILE}")
    print(f"bytes      : {len(raw)}   chars after strip: {len(tok)}")
    print(f"lines      : {len(raw.splitlines())}")
    print(f"prefix     : {tok[:5]}...  (a KGAT_ token, never printed in full)")
    if not tok:
        print("  -> the file is EMPTY")
        return 1

    body = json.dumps({"token": tok}).encode("utf-8")
    req = urllib.request.Request(
        INTROSPECT, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {tok}",
                 "User-Agent": "kaggle-api/2.2.5"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            code = r.status
            txt = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        code = e.code
        txt = e.read().decode("utf-8", "replace")
    except Exception as e:
        print(f"network error: {type(e).__name__}: {e}")
        return 1

    print(f"introspect : HTTP {code}")
    print(f"body       : {txt[:400]}")
    try:
        j = json.loads(txt)
    except Exception:
        j = {}
    active = j.get("active")
    user = j.get("username")
    print(f"active     : {active}")
    print(f"username   : {user}")
    print(f"expires_at : {j.get('exp')}")

    print()
    if code == 200 and active and user:
        print("VERDICT: the token is LIVE. The CLI should authenticate.")
        return 0
    if code in (400, 401, 403, 404):
        print("VERDICT: the token is NOT USABLE - the server rejected it.")
        print("  It is either REVOKED or EXPIRED (or the file holds the wrong")
        print("  value). This is NOT a CLI problem: the CLI found the file and")
        print("  sent it. Fix = mint a new token in the browser and install it.")
        return 1
    print("VERDICT: inconclusive - read the body above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
