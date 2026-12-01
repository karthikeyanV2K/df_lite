"""GPU quota for every account, from the route that actually answers.

    python runs/_quota_all.py

The CLI's `kaggle quota` needs the legacy kaggle.json path and prints a
table; the route that works for every account is

    GET https://www.kaggle.com/api/v1/kernels/quota

which answers JSON with timeUsed / totalTimeAllowed / refreshTime.
"""
import json
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kag  # noqa: E402

ALIASES = ["acc2", "main", "acc1", "acc3", "acc4"]
UA = {"User-Agent": "kaggle-api/2.2.5"}


def get(tok, url):
    req = urllib.request.Request(url, headers={**UA,
                                                "Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


for a in ALIASES:
    tok = kag.token_path(a).read_text(encoding="utf-8").strip()
    code, user, _scope = kag.introspect(a)
    qc, qt = get(tok, "https://www.kaggle.com/api/v1/kernels/quota")
    line = f"{a:5s} {kag.public_name(user) if code == 200 else '?':18s} HTTP {qc:3d}"
    if qc == 200:
        try:
            j = json.loads(qt)
            if "--full" in sys.argv:
                print(f"--- {a} raw ---")
                print(json.dumps(j, indent=1))
            g = j.get("gpuQuota", {}) or {}
            used = (g.get("timeUsed") or {}).get("seconds")
            total = (g.get("timeLimit") or {}).get("seconds")
            if total is None:
                total = (g.get("totalTimeAllowed") or {}).get("seconds")
            reserved = (g.get("timeReserved") or {}).get("seconds")
            line += (f"  used={used} total={total} reserved={reserved} "
                     f"refresh={j.get('quotaRefreshTime')}")
            if isinstance(total, (int, float)) and isinstance(used, (int, float)):
                line += f"  LEFT={(total-used)/3600.0:.2f} h"
        except Exception:
            line += "  " + qt[:160]
    else:
        line += "  " + qt[:100]
    print(line)
