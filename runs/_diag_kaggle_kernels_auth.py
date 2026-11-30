"""WHICH AUTH does /kernels/list actually accept?  (read-only)

    python runs/_diag_kaggle_kernels_auth.py

The token is LIVE - it lists datasets with a Bearer header (HTTP 200) - but
`/api/v1/kernels/list` answers 401 "Unauthenticated" with the same header.
So the question is not "is the token dead?" but "what does the kernels
endpoint accept?".

This tries the four plausible auth shapes on ONE read-only endpoint and
prints the real status for each. It never writes anything.
"""
from __future__ import annotations

import base64
import json
import pathlib
import sys
import urllib.error
import urllib.request

TOKEN_FILE = pathlib.Path.home() / ".kaggle" / "access_token"
USERNAME = "karthikeyanv2k"
KERNELS = "https://www.kaggle.com/api/v1/kernels/list?page=1&pageSize=1"
DATASETS = "https://www.kaggle.com/api/v1/datasets/list?page=1&pageSize=1"
UA = {"User-Agent": "kaggle-api/2.2.5", "X-Kaggle-ApiVersion": "2.2.5"}


def probe(label: str, url: str, headers: dict) -> tuple[str, int, str]:
    req = urllib.request.Request(url, method="GET", headers={**UA, **headers})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            code, txt = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        code, txt = e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        code, txt = -1, f"{type(e).__name__}: {e}"
    print(f"  {label:<44} HTTP {code}   {txt[:90]}")
    return label, code, txt


def main() -> int:
    tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
    basic = base64.b64encode(f"{USERNAME}:{tok}".encode()).decode()
    shapes = [
        ("Authorization: Bearer <token>", {"Authorization": f"Bearer {tok}"}),
        ("X-Kaggle-Authorization: <token>", {"X-Kaggle-Authorization": tok}),
        ("Authorization: Basic base64(user:token)",
         {"Authorization": f"Basic {basic}"}),
        ("Authorization: Bearer + X-Kaggle-Authorization",
         {"Authorization": f"Bearer {tok}",
          "X-Kaggle-Authorization": tok}),
    ]
    for name, url in (("DATASETS LIST (known good)", DATASETS),
                      ("KERNELS LIST (the failing one)", KERNELS)):
        print()
        print(name)
        print("-" * 74)
        for label, hdrs in shapes:
            probe(label, url, hdrs)
    print()
    print("Read that table: the shape that returns 200 on BOTH endpoints is")
    print("the one the project's tooling must use.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
