"""FIND OUR OWN KERNELS in the working web-internal list.

    python runs/_diag_kaggle_kernel_status3.py

The route works (HTTP 200) but it returns other people's public kernels,
so the filter shape is still wrong. This prints the real field names from
one returned kernel, then tries the plausible owner filters until the
response contains OUR slugs.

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

OUR_SLUGS = ("p6-anti-repetition-penalty", "dk-pretrain-s13",
             "dk-pretrain-s7331", "dk-pretrain-seat")

FILTERS = [
    ("userName", {"userName": "karthikeyanv2k"}),
    ("ownerUserName", {"ownerUserName": "karthikeyanv2k"}),
    ("ownerSlug", {"ownerSlug": "karthikeyanv2k"}),
    ("searchQuery", {"searchQuery": "karthikeyanv2k"}),
    ("mine", {"mine": True}),
    ("group=MY", {"group": "MY"}),
    ("group=MY + userName", {"group": "MY",
                              "userName": "karthikeyanv2k"}),
    ("kernelFilterCriteria.listRequest.group=MY",
     None),  # handled specially below
]


def call(tok: str, listreq: dict) -> tuple[int, str]:
    body = {"kernelFilterCriteria": {"listRequest": listreq}}
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode("utf-8"), method="POST",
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
    print("FIELD NAMES FROM ONE RETURNED KERNEL")
    print("=" * 76)
    code, txt = call(tok, {"pageSize": 1, "group": "EVERYONE"})
    j = json.loads(txt) if code == 200 else {}
    ks = j.get("kernels") or []
    if ks:
        k = ks[0]
        print("top-level kernel keys:")
        for key in sorted(k.keys()):
            v = k[key]
            if isinstance(v, (str, int, float, bool)) or v is None:
                print(f"   {key} = {str(v)[:90]}")
            else:
                print(f"   {key} = <{type(v).__name__}>")
    else:
        print("no kernels returned")

    print()
    print("=" * 76)
    print("WHICH FILTER FINDS OUR OWN KERNELS?")
    print("=" * 76)
    found = False
    for label, extra in FILTERS:
        if extra is None:
            listreq = {"pageSize": 50, "group": "MY"}
        else:
            listreq = {"pageSize": 50, "group": "EVERYONE", **extra}
        code, txt = call(tok, listreq)
        if code != 200:
            print(f"  {label:<40} HTTP {code}   {' '.join(txt.split())[:70]}")
            continue
        j = json.loads(txt)
        ks = j.get("kernels") or []
        authors = sorted({(k.get("author") or {}).get("userName")
                          for k in ks if (k.get("author") or {}).get("userName")})
        mine = [k for k in ks
                if any(s in json.dumps(k) for s in OUR_SLUGS)]
        print(f"  {label:<40} HTTP 200  {len(ks):3d} kernels   "
              f"authors={authors[:3]}")
        if mine:
            found = True
            print(f"      *** OURS: {len(mine)}")
            for k in mine:
                print(f"        {json.dumps(k)[:600]}")
    if not found:
        print()
        print("No filter found our kernels yet - see the field names above.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
