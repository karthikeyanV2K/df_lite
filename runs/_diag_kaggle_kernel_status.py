"""CAN WE STILL SEE KERNEL STATUS?  (read-only)

    python runs/_diag_kaggle_kernel_status.py

`/api/v1/kernels/list` answers 401 for every auth shape while
`/api/v1/datasets/list` answers 200 with the same token - so the kernels
API is the broken part. This probes the plausible status routes for the
two kernels this project owns and prints the real status for each, so
that "is anything running?" can be answered by MEASUREMENT rather than by
memory.

READ-ONLY: it only reads.
"""
from __future__ import annotations

import pathlib
import sys
import urllib.error
import urllib.request

TOKEN_FILE = pathlib.Path.home() / ".kaggle" / "access_token"
UA = {"User-Agent": "kaggle-api/2.2.5", "X-Kaggle-ApiVersion": "2.2.5"}

KERNELS = [
    ("df_lite P6", "karthikeyanv2k", "p6-anti-repetition-penalty"),
    ("deltakeep P6", "karthikeyanv2k", "p6-anti-repetition-penalty"),
]
# deltakeep's kernel slugs are different - list the candidates too
EXTRA = [
    ("deltakeep pretrain s13", "karthikeyanv2k", "dk-pretrain-s13"),
    ("deltakeep pretrain s7331", "karthikeyanv2k", "dk-pretrain-s7331"),
    ("deltakeep seat", "karthikeyanv2k", "dk-pretrain-seat"),
]

ROUTES = [
    ("v1 kernels/view", "https://www.kaggle.com/api/v1/kernels/view/{o}/{s}"),
    ("v1 kernels/status", "https://www.kaggle.com/api/v1/kernels/status/{o}/{s}"),
    ("v1 kernels/pull", "https://www.kaggle.com/api/v1/kernels/pull/{o}/{s}"),
    ("web kernels/list", "https://www.kaggle.com/api/i/kernels.KernelsService/ListKernels"),
]


def probe(url: str, tok: str, method="GET", body=None):
    data = body.encode("utf-8") if body else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={**UA, "Authorization": f"Bearer {tok}",
                 "Content-Type": "application/json"})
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
    print("IS ANYTHING RUNNING?  (every route, real status codes)")
    print("=" * 76)
    for label, owner, slug in KERNELS + EXTRA:
        print()
        print(f"{label}  ->  {owner}/{slug}")
        for rname, tmpl in ROUTES:
            url = tmpl.format(o=owner, s=slug)
            if "KernelsService" in url:
                # the web app's internal endpoint wants a JSON body
                code, txt = probe(url, tok, "POST",
                                  '{"pageSize":10,"group":"EVERYONE"}')
            else:
                code, txt = probe(url, tok)
            flat = " ".join(txt.split())[:100]
            mark = "OK " if code == 200 else "   "
            print(f"  {mark}{rname:<22} HTTP {code}   {flat}")
    print()
    print("A 200 on a kernels route means we CAN see the status.")
    print("All-401/404 means the kernels API is unreachable from here and")
    print("the only honest statement is that this tool cannot see it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
