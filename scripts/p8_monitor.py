"""MONITOR THE P8 RUN.

    python scripts/p8_monitor.py
    python scripts/p8_monitor.py --watch      # poll every 5 minutes

ONE COMMAND that says where the run is: the kernel's status, how long it
has been going, the tail of its log, and whether the result dataset has
appeared yet.

WHY IT EXISTS
-------------
The run takes ~6.85 GPU-hours plus however long the free-GPU queue takes
(it has been 3-4 hours). Polling that by hand means remembering which of
seven Kaggle routes answers what. This does it in one line, and it prints
the same fields every time, so two observations can be compared.

The routes it uses were all MEASURED on 2026-12-02 with a freshly rotated
token. With the old tokens they answered 401 and the project was told, for
weeks, that the kernel could only be launched in a browser. It could not -
it could not be launched at all from this machine. The rotation is what
fixed that, and this file is the evidence.

THE RULE THIS FILE FOLLOWS
---------------------------
A tool that prints a credential error is not evidence about the
credential, so every status here is the raw server answer, and a 404
(route gone) is never reported as a rejected token.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kag  # noqa: E402

OWNER = "karthikeyanv2k"
KERNEL = "p8-craft-continuation"
REF = f"{OWNER}/{KERNEL}"
RESULT_DATASET = f"{OWNER}/p8-craft-61k"
ALIAS = "acc2"          # the token file that holds the OWNER's account

UA = {"User-Agent": "kaggle-api/2.2.5"}


def post(tok: str, url: str, body: dict) -> tuple[int, str]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={**UA, "Authorization": f"Bearer {tok}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def get(tok: str, url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={**UA,
                                                "Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true",
                    help="keep polling until the run is not RUNNING")
    ap.add_argument("--every", type=int, default=300, help="poll seconds")
    args = ap.parse_args()

    tok = kag.token_path(ALIAS).read_text(encoding="utf-8").strip()

    while True:
        print("=" * 76)
        print(f"P8 MONITOR  {time.strftime('%Y-%m-%d %H:%M:%S')} local")
        print("=" * 76)

        # The route names are the ones the SDK actually calls
        # (kagglesdk/kernels/services/kernels_api_service.py), not guessed:
        #   GetKernelSessionStatus, ListKernelSessionOutput,
        #   DownloadKernelOutput. A guessed route answers 404 and looks
        #   like a refusal.
        code, txt = post(tok, "https://api.kaggle.com/v1/kernels.KernelsApiService/"
                              "GetKernelSessionStatus",
                         {"userName": OWNER, "kernelSlug": KERNEL})
        status = "?"
        try:
            status = json.loads(txt).get("status", "?")
        except Exception:
            pass
        print(f"  status            : {status}   (raw HTTP {code})")

        code, txt = post(tok, "https://api.kaggle.com/v1/kernels.KernelsApiService/"
                              "GetKernel",
                         {"userName": OWNER, "kernelSlug": KERNEL})
        try:
            md = json.loads(txt)["metadata"]
            print(f"  version           : {md.get('currentVersionNumber')}")
            print(f"  gpu / internet    : {md.get('enableGpu')} / "
                  f"{md.get('enableInternet')}")
            print(f"  machine           : {md.get('machineShape')}")
            print(f"  datasets attached : "
                  f"{', '.join(md.get('datasetDataSources') or [])}")
            print(f"  last run time     : {md.get('lastRunTime')}")
        except Exception:
            pass

        # the result dataset appears when the kernel's publish cell runs
        code, txt = get(tok, f"https://www.kaggle.com/api/v1/datasets/metadata/"
                              f"{RESULT_DATASET}")
        if code == 200:
            try:
                info = json.loads(txt)["info"]
                print(f"  RESULT DATASET    : PUBLISHED "
                      f"(private={info.get('isPrivate')})")
            except Exception:
                print("  RESULT DATASET    : PUBLISHED")
        else:
            print(f"  RESULT DATASET    : not yet (HTTP {code})")

        # the kernel's own output bundle: the files the run produced
        code, txt = post(tok, "https://api.kaggle.com/v1/kernels.KernelsApiService/"
                              "ListKernelSessionOutput",
                         {"userName": OWNER, "kernelSlug": KERNEL,
                          "pageSize": 200})
        files: list[str] = []
        try:
            j = json.loads(txt)
            for it in (j.get("output") or j.get("files") or []):
                n = it.get("name") or it.get("relativePath") or it.get("filePath")
                if n:
                    files.append(str(n))
        except Exception:
            pass
        print(f"  output files      : {len(files)}")
        for n in files[:25]:
            print(f"      {n}")
        if len(files) > 25:
            print(f"      ... and {len(files)-25} more")

        # the training log - empty while the kernel is queued
        code, txt = post(tok, "https://api.kaggle.com/v1/kernels.KernelsApiService/"
                              "GetKernelLogs",
                         {"userName": OWNER, "kernelSlug": KERNEL})
        tail = ""
        try:
            j = json.loads(txt)
            tail = "\n".join(str(x) for x in (j.get("logs") or j.get("output")
                                              or []))[-1500:]
        except Exception:
            tail = ""
        if tail.strip():
            print("  --- log tail ---")
            for line in tail.splitlines()[-18:]:
                print("   ", line[:170])
        else:
            print(f"  (no log yet - HTTP {code}; the kernel is likely still "
                  f"queued for a GPU)")

        print()
        if not args.watch:
            return 0
        if status not in ("RUNNING", "KernelWorkerStatus.RUNNING"):
            print("the run is no longer RUNNING - stop watching.")
            return 0
        time.sleep(args.every)


if __name__ == "__main__":
    sys.exit(main())
