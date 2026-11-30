"""ONE MORE ATTEMPT at the kernels API - service names + the quota route.

    python runs/_diag_kaggle_kernel_status4.py

READ-ONLY.
"""
from __future__ import annotations

import json
import pathlib
import sys
import urllib.error
import urllib.request

TOKEN_FILE = pathlib.Path.home() / ".kaggle" / "access_token"
UA = {"User-Agent": "kaggle-api/2.2.5", "X-Kaggle-ApiVersion": "2.2.5",
      "Content-Type": "application/json"}
HOST = "https://www.kaggle.com"

OUR = "karthikeyanv2k"
SLUG = "p6-anti-repetition-penalty"

SERVICES = [
    ("kernels.KernelsService/GetKernel",
     {"kernelSlug": SLUG, "ownerUserName": OUR}),
    ("kernels.KernelsService/GetKernelStatus",
     {"kernelSlug": SLUG, "ownerUserName": OUR}),
    ("kernels.KernelsService/ListUserKernels",
     {"userName": OUR, "pageSize": 20}),
    ("kernels.KernelsService/ListMyKernels", {"pageSize": 20}),
    ("kernels.KernelsService/GetScriptRun",
     {"kernelSlug": SLUG, "ownerUserName": OUR}),
    ("quota.QuotaService/GetQuota", {"userName": OUR}),
    ("account.AccountService/GetAccount", {"userName": OUR}),
]

GETS = [
    ("v1 quota", f"{HOST}/api/v1/quota"),
    ("v1 quota (owner)", f"{HOST}/api/v1/quota/{OUR}"),
    ("i quota list", f"{HOST}/api/i/quota.QuotaService/GetUserQuota"),
]


def post(tok, path, body):
    url = f"{HOST}/api/i/{path}"
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={**UA, "Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def get(tok, url):
    req = urllib.request.Request(
        url, method="GET",
        headers={**UA, "Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def main() -> int:
    tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
    print("=" * 76)
    print("INTERNAL SERVICES")
    print("=" * 76)
    for path, body in SERVICES:
        code, txt = post(tok, path, body)
        flat = " ".join(txt.split())
        mark = "OK " if code == 200 else "   "
        print(f"{mark}{path:<48} HTTP {code}   {flat[:120]}")
        if code == 200:
            print(f"      {txt[:1200]}")
    print()
    print("=" * 76)
    print("QUOTA ROUTES  (a running GPU kernel would show here)")
    print("=" * 76)
    for label, url in GETS:
        code, txt = get(tok, url)
        flat = " ".join(txt.split())
        mark = "OK " if code == 200 else "   "
        print(f"{mark}{label:<48} HTTP {code}   {flat[:160]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
