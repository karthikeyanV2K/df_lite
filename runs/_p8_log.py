"""Print the tail of a P8-arm kernel's log stream.

    python runs/_p8_log.py                 # P8, the last 40 lines
    python runs/_p8_log.py 200             # P8, the last 200 lines
    python runs/_p8_log.py --arm p8c       # the P8c control arm
    python runs/_p8_log.py --arm p8c --times

THE ARM IS A TABLE, NOT A COPY
-------------------------------
P8 runs on the owner's account and P8c runs on a family account, so they
have different tokens, different kernel slugs and different owners. The
slug in particular is NOT the metadata id: the CLI derives the kernel slug
from the kernel's TITLE, so P8c's kernel is `p8c-constant-floor-control`
and not `p8c-const-floor`. Asking for the wrong slug answers 403, which
looks exactly like a rejected token - the failure mode this project has
already been fooled by once. So the slug comes from scripts/p8_arms.py.
"""
import argparse
import json
import pathlib
import sys
import urllib.error
import urllib.request
from http.client import IncompleteRead

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p8_arms  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="p8", choices=sorted(p8_arms.ARMS))
ap.add_argument("--alias", default="", help="override the arm's account alias")
ap.add_argument("--kernel", default="", help="override the kernel slug")
ap.add_argument("--owner", default="", help="override the kernel owner")
ap.add_argument("n", nargs="?", default="", help="how many lines to print")
# These three were originally scanned out of sys.argv. They must be DECLARED
# too: argparse exits 2 on an unknown flag, so '--times' silently stopped
# working the moment the arm flags were added - a monitoring tool that
# prints nothing is worse than one that prints an error.
ap.add_argument("--times", action="store_true",
                help="print every timed tok/s and EVAL line")
ap.add_argument("--all", action="store_true", help="print every log line")
ap.add_argument("--raw", action="store_true",
                help="dump the raw stream when it is not parseable JSON")
args = ap.parse_args()

ARM = args.arm
a = p8_arms.ARMS[ARM]
OWNER = args.owner or p8_arms.owner_of(ARM)
KERNEL = args.kernel or a["kernel"]
tok = p8_arms.token_of(ARM) if not args.alias else (
    __import__("kag").token_path(args.alias).read_text(
        encoding="utf-8").strip())
N = int(args.n) if args.n else 40

# stdout, NOT stderr: PowerShell turns a native command's stderr into a
# NativeCommandError and the wrapper then reports exit code 1 for a run that
# succeeded. A monitoring tool must not look like a failure.
print(f"=== arm {ARM}: {OWNER}/{KERNEL} ===")
body = json.dumps({"userName": OWNER, "kernelSlug": KERNEL,
                   "waitForLogsUrlSeconds": 120}).encode()
req = urllib.request.Request(
    "https://api.kaggle.com/v1/kernels.KernelsApiService/"
    "GetKernelSessionLogsStream",
    data=body, method="POST",
    headers={"User-Agent": "kaggle-api/2.2.5",
             "Authorization": f"Bearer {tok}",
             "Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode("utf-8", "replace")
except IncompleteRead as e:
    # the stream is chunked and the server closes it while the session is
    # still writing; the PARTIAL body is still valid JSON often enough to
    # read. Truncated JSON is handled below.
    raw = (e.partial or b"").decode("utf-8", "replace")
    print(f"(incomplete read: {len(raw):,} bytes)")
except urllib.error.HTTPError as e:
    raw = e.read().decode("utf-8", "replace")
    print(f"HTTP {e.code}")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
    sys.exit(1)

# the log is a JSON ARRAY of {stream_name, time, data}
try:
    events = json.loads(raw)
except Exception:
    if "--raw" in sys.argv:
        print("---- first 1200 chars ----")
        print(raw[:1200])
        print("---- last 800 chars ----")
        print(raw[-800:])
    # the stream is SSE-ish: each event is prefixed with "data: "
    events = []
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
        else:
            events = []

if isinstance(events, dict):
    events = events.get("logs") or events.get("events") or []
lines = []
for ev in events:
    if not isinstance(ev, dict):
        continue
    d = ev.get("data")
    if not d:
        continue
    d = str(d).rstrip("\n")
    name = ev.get("stream_name", "")
    for piece in d.split("\n"):
        lines.append((name, piece))

print(f"--- {len(lines)} log lines ---")
if "--all" in sys.argv:
    N = 10 ** 9
if "--times" in sys.argv:
    print("--- timed lines (session seconds) ---")
    for ev in events:
        if not isinstance(ev, dict):
            continue
        d = ev.get("data")
        if not d:
            continue
        for piece in str(d).rstrip("\n").split("\n"):
            if "tok/s" in piece or "EVAL" in piece:
                print(f"  t={ev.get('time')}  {piece[:120]}")
    print()
for name, line in lines[-N:]:
    tag = "E" if name == "stderr" else "O"
    print(f"[{tag}] {line[:200]}")
