"""Print the tail of the P8 kernel's log stream.

    python runs/_p8_log.py            # last 40 lines
    python runs/_p8_log.py 200        # last 200 lines
"""
import json
import pathlib
import sys
import urllib.error
import urllib.request
from http.client import IncompleteRead

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kag  # noqa: E402

OWNER = "karthikeyanv2k"
KERNEL = "p8-craft-continuation"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40

tok = kag.token_path("acc2").read_text(encoding="utf-8").strip()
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
