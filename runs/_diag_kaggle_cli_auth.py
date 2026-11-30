"""WHY does the Kaggle CLI refuse a LIVE token?  (read-only)

    python runs/_diag_kaggle_cli_auth.py

WHAT THIS IS
============
On 2026-11-30 the Kaggle CLI (2.2.5) printed "Authentication required to
call the Kaggle API" for EVERY command, on a machine whose token file held
a live token. The raw API said HTTP 200 with the right username. So the
failure was in the CLI, not the credential.

This script finds out WHICH auth path the CLI took and why it failed, by
walking the client's own code with the logger turned up.

READ-ONLY: it authenticates and inspects. It issues no write.
"""
from __future__ import annotations

import logging
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

TOKEN_FILE = pathlib.Path.home() / ".kaggle" / "access_token"


def main() -> int:
    logging.basicConfig(level=logging.DEBUG,
                        format="    [%(name)s] %(message)s")
    for noisy in ("urllib3", "requests", "kagglesdk", "charset_normalizer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk import get_access_token_from_env

    tok, source = get_access_token_from_env()
    print("=" * 74)
    print("THE CLI'S OWN AUTH PATH, STEP BY STEP")
    print("=" * 74)
    print(f"the SDK found a token from: {source}   (length {len(tok or '')})")

    api = KaggleApi()
    api._load_config()
    cv = api.config_values
    print(f"config after loading: {sorted(cv.keys())}")
    print(f"  username = {cv.get('username')!r}")
    print(f"  key present = {'key' in cv}   "
          f"token present = {'token' in cv}")

    # ---- path 1: the access token ----
    print()
    print("PATH 1  _authenticate_with_access_token()")
    name = api._introspect_token(tok)
    print(f"  _introspect_token returned: {name!r}")
    print(f"  -> the CLI requires a NON-EMPTY username here. It got "
          f"{'one' if name else 'NOTHING'}.")
    if not name:
        print("  -> so the CLI prints 'Authentication required' EVEN THOUGH")
        print("     the server returned HTTP 200 with a valid username.")

    # ---- path 2: the legacy API key ----
    print()
    print("PATH 2  _authenticate_with_legacy_apikey()")
    ok2 = api._authenticate_with_legacy_apikey()
    print(f"  returned: {ok2}")
    print(f"  (needs both 'username' and 'key' in the config)")

    # ---- what the HTTP client would actually send ----
    print()
    print("THE REQUEST AUTH THE CLIENT WOULD USE")
    client = api.build_kaggle_client()
    http = getattr(client, "_http_client", None)
    if http is not None:
        print(f"  client _api_token set: {http._api_token is not None}")
        print(f"  client _username set : {bool(http._username)}")
        print(f"  client _password set : {bool(http._password)}")
        print("  (the HTTP client PREFERS the bearer token; the legacy path")
        print("   only decides whether authenticate() says yes)")

    print()
    print("=" * 74)
    print("VERDICT")
    print("=" * 74)
    if not name and ok2:
        print("The CLI IS BROKEN, not the token: the introspect response")
        print("omits the 'active' field, the client treats its absence as")
        print("'inactive', and it never reaches the legacy path that would")
        print("have worked.  THE FIX: make the legacy path reachable.")
    elif not name:
        print("The introspect response is missing 'active' AND the legacy")
        print("path is not configured. Both must be fixed.")
    else:
        print("The CLI's token path works; something else is wrong.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
