"""Print the stdout stream of a Kaggle kernel log (JSON lines)."""
import json
import sys

raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
out = []
for line in raw.splitlines():
    line = line.strip().lstrip(",")
    if not line.startswith("{"):
        continue
    try:
        rec = json.loads(line)
    except Exception:
        continue
    if rec.get("stream_name") == "stdout":
        data = rec.get("data", "").rstrip()
        if data:
            out.append(f"{rec.get('time'):>9} {data}")
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 60
print("\n".join(out[-limit:]))
