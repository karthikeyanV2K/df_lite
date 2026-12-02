"""MONITOR A P8-ARM RUN.

    python scripts/p8_monitor.py                 # P8, the owner's account
    python scripts/p8_monitor.py --arm p8c       # the constant-floor control
    python scripts/p8_monitor.py --arm both      # both arms, one after another
    python scripts/p8_monitor.py --watch         # poll every 5 minutes

ONE COMMAND that says where the run is: the kernel's status, how long it
has been going, the tail of its log, and whether the result dataset has
appeared yet.

THE TWO ARMS ARE NOT THE SAME ACCOUNT
-------------------------------------
P8 runs on the owner's account; P8c runs on a family account. So they need
different tokens, different kernel slugs and different dataset slugs, and
the family account's real username is MEASURED from its token rather than
written into this public repository. All of that lives in
scripts/p8_arms.py, so this file carries no second copy of it.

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
from http.client import IncompleteRead

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kag  # noqa: E402
import p8_arms  # noqa: E402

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


def live_log(tok: str, owner: str, kernel: str) -> list[str]:
    """The last lines of a RUNNING kernel's log.

    The stream is chunked and the server closes it mid-write, so an
    IncompleteRead is normal and its PARTIAL body is still useful. The body
    is either a JSON array of {stream_name, time, data} or SSE-ish lines
    prefixed with 'data: '. Both are handled; an unparseable tail is
    dropped rather than guessed at.
    """
    body = json.dumps({"userName": owner, "kernelSlug": kernel,
                       "waitForLogsUrlSeconds": 30}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.kaggle.com/v1/kernels.KernelsApiService/"
        "GetKernelSessionLogsStream", data=body, method="POST",
        headers={**UA, "Authorization": f"Bearer {tok}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode("utf-8", "replace")
    except IncompleteRead as e:
        raw = (e.partial or b"").decode("utf-8", "replace")
    except Exception:
        return []
    events = []
    try:
        events = json.loads(raw)
    except Exception:
        for line in raw.splitlines():
            if line.startswith("data: "):
                try:
                    events.append(json.loads(line[6:]))
                except Exception:
                    pass
        if not events:
            cut = raw.rfind("},")
            if cut > 0:
                try:
                    events = json.loads(raw[: cut + 1] + "]")
                except Exception:
                    events = []
    if isinstance(events, dict):
        events = events.get("logs") or events.get("events") or []
    out: list[str] = []
    for ev in events:
        if not isinstance(ev, dict) or not ev.get("data"):
            continue
        for piece in str(ev["data"]).rstrip("\n").split("\n"):
            if piece.strip():
                out.append(piece)
    return out


def poll(arm: str, recovery: bool = False) -> str:
    """One observation of one arm. Returns the kernel's status."""
    OWNER = p8_arms.owner_of(arm)
    KERNEL = p8_arms.ARMS[arm]["kernel"]
    if recovery:
        KERNEL = p8_arms.ARMS[arm]["recovery_kernel"]
    RESULT_DATASET = p8_arms.dataset_slug(arm, OWNER, p8_arms.TARGET_STEP)
    tok = p8_arms.token_of(arm)

    if True:
        print("=" * 76)
        print(f"{p8_arms.ARMS[arm]['label']}  "
              f"{time.strftime('%Y-%m-%d %H:%M:%S')} local"
              + ("  [read recovery]" if recovery else ""))
        print(f"  {OWNER}/{KERNEL}")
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
            print(f"      expected slug : {RESULT_DATASET}")
            print("      a session that stopped SHORT of the target step "
                  "publishes under its OWN step instead, so an intermediate "
                  "dataset is not a failure - it is the continuation input.")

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

        # THE LIVE LOG. `GetKernelLogs` (and the CLI's `kernels logs`) is
        # EMPTY or 404 while a kernel is RUNNING - that is a property of the
        # route, not of the run. The old version of this file printed "the
        # kernel is likely still queued for a GPU" while the run was at step
        # 55,350, which is a monitoring tool reporting the opposite of the
        # truth. The STREAM route answers while the run is live, so use it.
        lines = live_log(tok, OWNER, KERNEL)
        if lines:
            print("  --- live log tail ---")
            for line in lines[-10:]:
                print("   ", line[:170])
        else:
            print("  (no live log lines; the kernel is queued or the stream "
                  "is not open yet - check `status` above, not this line)")

        print()
    return status


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="p8",
                    choices=sorted(p8_arms.ARMS) + ["both"],
                    help="which arm to watch; 'both' prints one then the other")
    ap.add_argument("--recovery", action="store_true",
                    help="watch the arm's READ-RECOVERY kernel instead of "
                         "the training kernel (both training sessions "
                         "reached 61,035 and died in the read phase)")
    ap.add_argument("--watch", action="store_true",
                    help="keep polling until the run is not RUNNING")
    ap.add_argument("--every", type=int, default=300, help="poll seconds")
    args = ap.parse_args()

    arms = sorted(p8_arms.ARMS) if args.arm == "both" else [args.arm]
    while True:
        statuses = {}
        for arm in arms:
            statuses[arm] = poll(arm, recovery=args.recovery)
        if not args.watch:
            return 0
        running = [a for a, s in statuses.items()
                   if s in ("RUNNING", "KernelWorkerStatus.RUNNING")]
        if not running:
            print("no arm is RUNNING any more - stop watching.")
            return 0
        print(f"still running: {', '.join(running)}; "
              f"sleeping {args.every}s")
        time.sleep(args.every)


if __name__ == "__main__":
    sys.exit(main())
