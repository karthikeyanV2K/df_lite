"""Extract the Kaggle session log's stdout into a plain text file so it can be
grepped. The downloaded log is a stream of JSON-ish lines with a "data" field.

Read-only.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "kaggle" / "out_p6" / "p6-anti-repetition-penalty.log"
OUT = ROOT / "runs" / "_p6_session_log.txt"

chunks = []
for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
    s = line.strip().lstrip(",")
    if not s.startswith("{"):
        continue
    try:
        obj = json.loads(s)
    except Exception:
        continue
    d = obj.get("data")
    if isinstance(d, str):
        chunks.append(d)

text = "".join(chunks)
OUT.write_text(text, encoding="utf-8")
print(f"wrote {OUT}  ({len(text):,} chars, {text.count(chr(10)):,} lines)")
