"""PROBE: what can each Kaggle token actually do, measured route by route.

    python runs/_kaggle_token_capability.py            # all accounts
    python runs/_kaggle_token_capability.py main acc2  # just these

WHY THIS FILE EXISTS
--------------------
The project's blocker is that `kaggle kernels push` answers 401 from this
machine while `kaggle datasets list` answers 200 with the SAME token. That
is a strange combination, and "the token is bad" does not explain it: a bad
token would fail both.

This measures it instead of guessing. For every token file it asks each
route family and prints the raw HTTP status:

  introspect     who the token belongs to, and its scope
  datasets/list  the CONTROL - it works today, so it proves the token is
                 usable and the host is reachable
  kernels/List   the route the CLI's `kernels list` uses
  kernels/i/...  the www.kaggle.com/api/i route family
  blobs/Start    the file-upload route (the dataset-upload 401)

THE RULES
---------
* A token is never printed. Only a 10-hex fingerprint of its sha256 and
  its first 9 characters, which are not enough to use it.
* Every request here is READ-ONLY. Nothing is created, pushed or deleted.
* A credential error printed by a tool is NOT evidence about the
  credential. This script reports the raw status so a route that does not
  exist (404) is never mistaken for a rejected token (401/403).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kag  # noqa: E402

UA = {"User-Agent": "kaggle-api/2.2.5"}


def probe(method: str, url: str, tok: str, body: dict | None = None,
          auth: bool = True) -> tuple[int, str]:
    headers = dict(UA)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if auth and tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def short(txt: str) -> str:
    return " ".join(txt.split())[:160]


def main() -> int:
    aliases = sys.argv[1:] or ["main", "acc1", "acc2", "acc3", "acc4"]
    for alias in aliases:
        try:
            tp = kag.token_path(alias)
        except SystemExit as e:
            print(f"== {alias}: {e}")
            continue
        tok = tp.read_text(encoding="utf-8").strip()
        fp = hashlib.sha256(tok.encode()).hexdigest()[:10]
        print("=" * 84)
        print(f"== {alias}   file={tp.name}   fp={fp}   "
              f"prefix={tok[:9]}   len={len(tok)}")
        print("=" * 84)

        code, txt = probe("POST", "https://www.kaggle.com/api/v1/oauth2/introspect",
                          tok, {"token": tok})
        user = scope = ""
        try:
            j = json.loads(txt)
            user = j.get("username") or ""
            scope = j.get("scope") or ""
            if not scope:
                scope = " ".join(j.get("scopeList") or [])
        except Exception:
            pass
        print(f"  introspect            HTTP {code:<4} user={user or '?':<22} "
              f"scope={scope or '-'}")

        code, txt = probe("GET", "https://www.kaggle.com/api/v1/datasets/list",
                          tok)
        print(f"  datasets/list (CTRL)  HTTP {code:<4} {short(txt)[:90]}")

        # The quota route is a www.kaggle.com/api/v1 route, NOT one of the
        # api.kaggle.com service families - which is why the earlier probe of
        # api.kaggle.com/v1/accounts.AccountsService/GetQuota answered 404
        # and looked like "the route does not exist". It does exist.
        code, txt = probe("GET", "https://www.kaggle.com/api/v1/kernels/quota",
                          tok)
        quota = ""
        try:
            j = json.loads(txt)
            g = j.get("gpuQuota") or j.get("gpu_quota") or {}
            quota = (f"used={g.get('used')} left={g.get('remaining', g.get('left'))} "
                     f"limit={g.get('limit', g.get('total'))} "
                     f"refresh={j.get('quotaRefreshTime', j.get('quota_refresh_time'))}")
        except Exception:
            quota = short(txt)[:90]
        print(f"  kernels/quota         HTTP {code:<4} {quota}")

        code, txt = probe(
            "POST",
            "https://api.kaggle.com/v1/kernels.KernelsApiService/ListKernels",
            tok, {"group": "everyone", "pageSize": 1, "sortBy": "hotness"})
        print(f"  kernels/ListKernels   HTTP {code:<4} {short(txt)[:90]}")

        code, txt = probe(
            "POST",
            "https://www.kaggle.com/api/i/kernels.KernelsService/ListKernels",
            tok, {"pageSize": 1})
        print(f"  kernels/i/ListKernels HTTP {code:<4} {short(txt)[:90]}")

        code, txt = probe(
            "POST",
            "https://api.kaggle.com/v1/blobs.BlobApiService/StartBlobUpload",
            tok, {"uploadId": "probe"})
        print(f"  blobs/StartBlobUpload HTTP {code:<4} {short(txt)[:90]}")

        # the same kernels route with NO auth header: if it also answers
        # 401, the refusal is not about the token at all
        code, txt = probe(
            "POST",
            "https://api.kaggle.com/v1/kernels.KernelsApiService/ListKernels",
            "", {"group": "everyone", "pageSize": 1}, auth=False)
        print(f"  kernels/ListKernels NO-AUTH HTTP {code:<4} {short(txt)[:90]}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
