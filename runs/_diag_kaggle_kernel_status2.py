"""CAN WE SEE KERNEL STATUS?  The web-internal route needs the right body.

    python runs/_diag_kaggle_kernel_status2.py

`/api/i/kernels.KernelsService/ListKernels` ROUTES (it answered with a
specific complaint about the request shape, not an auth error), so it is
the one route that might still give us kernel status. This tries the
plausible protobuf-JSON bodies and prints the real status for each.

READ-ONLY: it only lists.
"""
from __future__ import annotations

import json
import pathlib
import sys
import urllib.error
import urllib.request

TOKEN_FILE = pathlib.Path.home() / ".kaggle" / "access_token"
URL = "https://www.kaggle.com/api/i/kernels.KernelsService/ListKernels"
UA = {"User-Agent": "kaggle-api/2.2.5", "X-Kaggle-ApiVersion": "2.2.5",
      "Content-Type": "application/json"}

BODIES = [
    ("criteria.listRequest",
     {"kernelFilterCriteria": {"listRequest": {"pageSize": 20,
                                               "group": "EVERYONE"}}}),
    ("criteria.listRequest + owner",
     {"kernelFilterCriteria": {"listRequest": {"pageSize": 20,
                                               "group": "EVERYONE",
                                               "userName": "karthikeyanv2k"}}}),
    ("criteria.listRequest + ownerSlug",
     {"kernelFilterCriteria": {"listRequest": {"pageSize": 20,
                                               "group": "EVERYONE",
                                               "ownerSlug": "karthikeyanv2k"}}}),
    ("criteria.listRequest, list all",
     {"kernelFilterCriteria": {"listRequest": {"pageSize": 20,
                                               "group": "EVERYONE",
                                               "sortBy": "DATE_CREATED",
                                               "sortDirection": "DESCENDING"}}}),
]


def main() -> int:
    tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
    print("=" * 76)
    print("THE WEB-INTERNAL KERNELS LIST - WHICH BODY SHAPE WORKS?")
    print("=" * 76)
    for label, body in BODIES:
        req = urllib.request.Request(
            URL, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={**UA, "Authorization": f"Bearer {tok}"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                code, txt = r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            code, txt = e.code, e.read().decode("utf-8", "replace")
        except Exception as e:
            code, txt = -1, f"{type(e).__name__}: {e}"
        flat = " ".join(txt.split())
        mark = "OK " if code == 200 else "   "
        print(f"{mark}{label:<34} HTTP {code}   {flat[:150]}")
        if code == 200:
            try:
                j = json.loads(txt)
            except Exception:
                continue
            kernels = (j.get("kernels") or j.get("listKernelsResult", {})
                       .get("kernels") or [])
            print(f"      {len(kernels)} kernel(s) returned")
            for k in kernels[:20]:
                print(f"        {k.get('kernelSlug') or k.get('slug')!r:45} "
                      f"{k.get('runState') or k.get('state') or k.get('currentState')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
