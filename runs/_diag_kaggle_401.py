"""What does the request actually return?  (read-only)

    python runs/_diag_kaggle_401.py

The CLI prints the SAME "Authentication required" banner in two different
situations:
  * `authenticate()` gave up  (the token could not be introspected), and
  * the request came back 401 (the token was REJECTED by the server).
This script tells them apart by making one authenticated READ-ONLY call
and printing the real status code and body.
"""
from __future__ import annotations

import json
import pathlib
import sys
import urllib.error
import urllib.request

TOKEN_FILE = pathlib.Path.home() / ".kaggle" / "access_token"

# read-only endpoints on the host that actually routes (/api/v1/)
CALLS = [
    ("GET", "https://www.kaggle.com/api/v1/kernels/list?page=1&pageSize=1",
     None),
    ("GET", "https://www.kaggle.com/api/v1/datasets/list?page=1&pageSize=1",
     None),
]


def main() -> int:
    tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
    print("=" * 74)
    print("ONE AUTHENTICATED READ-ONLY CALL, WITH THE REAL STATUS")
    print("=" * 74)
    for method, url, body in CALLS:
        data = body.encode("utf-8") if body else None
        req = urllib.request.Request(
            url, data=data, method=method,
            headers={"Authorization": f"Bearer {tok}",
                     "User-Agent": "kaggle-api/2.2.5",
                     "X-Kaggle-ApiVersion": "2.2.5"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                code, txt = r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            code, txt = e.code, e.read().decode("utf-8", "replace")
        except Exception as e:
            code, txt = -1, f"{type(e).__name__}: {e}"
        print()
        print(f"{method} {url.split('?')[0]}")
        print(f"   -> HTTP {code}")
        print(f"   body: {txt[:220]}")
    print()
    print("A 200 here means the token WORKS and the CLI's problem is")
    print("elsewhere. A 401 means the token is being REJECTED by the API")
    print("even though /oauth2/introspect accepts it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
