"""WHICH kernels endpoint still works?  (read-only)

    python runs/_diag_kaggle_kernel_endpoints.py

`/api/v1/kernels/list` answers 401 for EVERY auth shape, while
`/api/v1/datasets/list` answers 200 for all of them with the SAME token.
So the credential is fine and the ENDPOINT is the problem.

This probes the candidate kernels endpoints for a kernel that is known to
exist, and prints the real status for each. READ-ONLY.
"""
from __future__ import annotations

import pathlib
import sys
import urllib.error
import urllib.request

TOKEN_FILE = pathlib.Path.home() / ".kaggle" / "access_token"
UA = {"User-Agent": "kaggle-api/2.2.5", "X-Kaggle-ApiVersion": "2.2.5"}

# known kernels: df_lite's P6 kernel and deltakeep's P6 kernel
CANDIDATES = [
    ("GET  v1 kernels/list",
     "https://www.kaggle.com/api/v1/kernels/list?page=1&pageSize=1", None),
    ("GET  v1 kernels/view",
     "https://www.kaggle.com/api/v1/kernels/view/karthikeyanv2k/"
     "p6-anti-repetition-penalty", None),
    ("GET  v1 kernels/status",
     "https://www.kaggle.com/api/v1/kernels/status/karthikeyanv2k/"
     "p6-anti-repetition-penalty", None),
    ("GET  v1 kernels/output",
     "https://www.kaggle.com/api/v1/kernels/output/karthikeyanv2k/"
     "p6-anti-repetition-penalty", None),
    ("GET  v1 kernels/list (user)",
     "https://www.kaggle.com/api/v1/kernels/list?user=karthikeyanv2k"
     "&page=1&pageSize=1", None),
    ("GET  v1 kernels/list (owner)",
     "https://www.kaggle.com/api/v1/kernels/list?owner=karthikeyanv2k"
     "&page=1&pageSize=1", None),
    ("GET  v1 datasets/list (control)",
     "https://www.kaggle.com/api/v1/datasets/list?page=1&pageSize=1", None),
]


def main() -> int:
    tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
    print("=" * 74)
    print("WHICH KERNELS ENDPOINT STILL WORKS?")
    print("=" * 74)
    print(f"token: {tok[:5]}...  ({len(tok)} chars, never printed in full)")
    print()
    good = []
    for label, url, body in CANDIDATES:
        data = body.encode("utf-8") if body else None
        req = urllib.request.Request(
            url, data=data, method="POST" if data else "GET",
            headers={**UA, "Authorization": f"Bearer {tok}"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                code, txt = r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            code, txt = e.code, e.read().decode("utf-8", "replace")
        except Exception as e:
            code, txt = -1, f"{type(e).__name__}: {e}"
        mark = "OK " if code == 200 else "   "
        print(f"{mark}{label:<34} HTTP {code}   {txt[:110]}")
        if code == 200:
            good.append(label)
    print()
    if good:
        print("WORKING:")
        for g in good:
            print(f"  * {g}")
    else:
        print("No kernels endpoint answered 200 - the Kaggle kernels API is")
        print("not reachable from this token/host pair at all.")
    print()
    print("The control line proves the token works, so a 401 on the kernels")
    print("lines is an ENDPOINT fault, not a credential fault.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
