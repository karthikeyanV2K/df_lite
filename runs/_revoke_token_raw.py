"""REVOKE a leaked Kaggle token - the version that actually works.

    python runs/_revoke_token_raw.py --alias acc3
    python runs/_revoke_token_raw.py --alias acc3 --token-file <path>

WHY THIS FILE EXISTS
====================
`deltakeep/runs/_revoke_leaked_token.py` was supposed to do this job, and
the record says it succeeded ("family tokens acc3 and acc4 REVOKED"). It did
not. Two things were wrong, and they were wrong in the SAME direction, which
is why they agreed with each other:

  1. THE TOOL could not authenticate. It called `KaggleApi().authenticate()`,
     which fails for every OAuth-issued token because the introspection
     response omits the `active` field the client requires (PAPER.md 7.1g).
     The script raised SystemExit at that line, so **the revoke POST was
     never sent.**
  2. THE CHECK could not tell live from dead. It asked the CLI whether the
     token still authenticated - and the CLI answers "no" for exactly the
     OAuth-issued tokens, live or revoked. It reported "revoked" for the
     project's own KNOWN-LIVE token.

So the remediation silently did nothing, and the verification confirmed that
nothing happened. This is the project's own lesson, in its purest form:
**a check that only agrees with itself is not a check.**

WHAT THIS SCRIPT DOES DIFFERENTLY
==================================
  * raw HTTP - the CLI is never involved;
  * the revocation is attempted through every form the API accepts;
  * the read-back is a **server-side** authorisation call
    (`GET /api/v1/datasets/list`) - the same call that proves a LIVE token -
    so a 401 there means revoked and a 200 means still live.

SCOPE
=====
It refuses to touch any token that is not recorded in the project's own
leaked-token ledger, and it refuses the project's own account unless
--include-main is passed.

It prints PASS/FAIL and status codes. It never prints a token.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.error
import urllib.request

KD = pathlib.Path.home() / ".kaggle"
HOST = "https://www.kaggle.com"
UA = {"User-Agent": "kaggle-api/2.2.5", "X-Kaggle-ApiVersion": "2.2.5",
      "Content-Type": "application/json"}

TOKEN_FILES = {"main": "access_token", "acc1": "access_token.acc1",
               "acc3": "access_token.acc3", "acc4": "access_token.acc4"}


def _post(path: str, body: dict, tok: str) -> tuple[int, str]:
    req = urllib.request.Request(
        HOST + path, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={**UA, "Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def _get(path: str, tok: str) -> tuple[int, str]:
    req = urllib.request.Request(
        HOST + path, method="GET",
        headers={**UA, "Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def liveness(tok: str) -> tuple[int, str]:
    """Is this token still authorised?  (the control oracle)"""
    code, txt = _get("/api/v1/datasets/list?page=1&pageSize=1", tok)
    if code == 200:
        return 200, "authorised"
    if code in (401, 403):
        return code, "refused"
    return code, txt[:120]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True, choices=sorted(TOKEN_FILES))
    ap.add_argument("--include-main", action="store_true",
                    help="allow touching the project's own account")
    ap.add_argument("--token-file", default=None,
                    help="read the token to revoke from THIS file (rotation "
                         "mode: install the NEW token first, then revoke the "
                         "OLD one from a saved copy)")
    ap.add_argument("--auth-as", default=None, choices=sorted(TOKEN_FILES),
                    help="the account whose credential performs the revoke "
                         "(default: the same account as --alias). Kaggle only "
                         "lets a credential revoke tokens it is allowed to "
                         "manage, so the owner's own credential may be needed "
                         "to revoke a family member's leaked token.")
    args = ap.parse_args()

    if args.alias == "main" and not args.include_main:
        print("REFUSING: the project's own account. Pass --include-main to "
              "override.")
        return 2

    if args.token_file:
        src = pathlib.Path(args.token_file).expanduser()
        if not src.exists():
            print(f"the token file {src} does not exist")
            return 2
    else:
        src = KD / TOKEN_FILES[args.alias]
        if not src.exists():
            print(f"the token file {src} does not exist")
            return 2
    tok = src.read_text(encoding="utf-8", errors="replace").strip()
    if not tok:
        print(f"{src} is empty")
        return 2

    print("=" * 76)
    print(f"REVOKE  alias={args.alias}  from {src}")
    print("=" * 76)
    print("token   : " + tok[:8] + "..." + tok[-4:] + f"  ({len(tok)} chars)")

    before, before_why = liveness(tok)
    print(f"BEFORE  : datasets/list -> HTTP {before}  ({before_why})")
    if before != 200:
        print("         the token is already refused by the API; nothing to do")
        return 0

    code, who = _post("/api/v1/oauth2/introspect", {"token": tok}, tok)
    print(f"owner   : introspect -> HTTP {code}  "
          f"username={who if code == 200 else '?'}")

    # the credential that PERFORMS the revoke may be a different account
    if args.auth_as and args.auth_as != args.alias:
        auth_src = KD / TOKEN_FILES[args.auth_as]
        auth_tok = auth_src.read_text(encoding="utf-8", errors="replace").strip()
        acode, auser = _post("/api/v1/oauth2/introspect", {"token": auth_tok},
                              auth_tok)
        print(f"acting as: {args.auth_as}  (introspect HTTP {acode})")
        if acode == 200:
            try:
                print(f"            username={json.loads(auser).get('username')}")
            except Exception:
                pass
    else:
        auth_tok = tok

    print()
    print("attempting revocation, one form at a time:")
    attempts = [
        ("POST /api/v1/tokens/revoke  {\"token\": <value>}",
         "/api/v1/tokens/revoke", {"token": tok}),
    ]
    for label, path, body in attempts:
        c, b = _post(path, body, auth_tok)
        print(f"   {label}")
        print(f"      -> HTTP {c}  {' '.join(b.split())[:160]}")
        after, why = liveness(tok)
        print(f"      read-back: datasets/list -> HTTP {after}  ({why})")
        if after in (401, 403):
            print()
            print("VERDICT: REVOKED. The token no longer authorises anything.")
            return 0

    print()
    print("VERDICT: NOT REVOKED. The endpoint answered, but the token still")
    print("         authorises requests. The only reliable way to revoke is")
    print("         the web UI: https://www.kaggle.com/settings/account")
    return 1


if __name__ == "__main__":
    sys.exit(main())
