"""Dump the raw GetKernel response for the P8 kernel, looking for the
kernel_session_id that CancelKernelSession needs.

    python runs/_p8_kernel_raw.py
"""
import json
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kag  # noqa: E402

OWNER = "karthikeyanv2k"
KERNEL = "p8-craft-continuation"
tok = kag.token_path("acc2").read_text(encoding="utf-8").strip()


def post(route, body):
    req = urllib.request.Request(
        f"https://api.kaggle.com/v1/kernels.KernelsApiService/{route}",
        data=json.dumps(body).encode(), method="POST",
        headers={"User-Agent": "kaggle-api/2.2.5",
                 "Authorization": f"Bearer {tok}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


for route, body in (("GetKernel", {"userName": OWNER, "kernelSlug": KERNEL}),
                    ("GetKernelSessionStatus",
                     {"userName": OWNER, "kernelSlug": KERNEL}),
                    ("ListKernels", {"userName": OWNER,
                                     "kernelFilterCriteria": {"listRequest": {}}})):
    code, txt = post(route, body)
    print(f"=== {route} HTTP {code} ===")
    try:
        print(json.dumps(json.loads(txt), indent=1)[:4000])
    except Exception:
        print(txt[:1500])
    print()
