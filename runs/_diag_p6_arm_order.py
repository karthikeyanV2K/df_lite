"""Confirm the ORDER the arms ran in, and the trainer selftest, from the
Kaggle session log.

The question: A0 (the control) ran 1452 steps instead of the registered
2000, and its throughput at step 25 was 4,524 tok/s against A1's 17,334.
Was A0 simply the FIRST arm, paying the session's cold-start cost for a
4 GB corpus that the later arms found already in the page cache?

Read-only: parses the downloaded session log.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "kaggle" / "out_p6" / "p6-anti-repetition-penalty.log"

raw = LOG.read_text(encoding="utf-8", errors="replace")

# The Kaggle log is a stream of JSON-ish lines with a "data" field.
chunks = []
for line in raw.splitlines():
    line = line.strip().lstrip(",")
    if not line.startswith("{"):
        continue
    try:
        obj = json.loads(line)
    except Exception:
        continue
    d = obj.get("data")
    if isinstance(d, str):
        chunks.append(d)
text = "".join(chunks)

print("=" * 74)
print("1. the order the arms were launched, and the wall time each took")
print("=" * 74)
for m in re.finditer(
        r"(?:===|ARM|arm)\s*([A-Z0-9]+)\b.{0,120}?λ\s*=?\s*([0-9.]+)",
        text):
    pass  # format varies; the explicit markers below are the reliable ones

markers = []
for m in re.finditer(r"ARM\s+([A-Z0-9]+)", text):
    markers.append((m.start(), m.group(1)))
seen = []
for pos, arm in markers:
    if not seen or seen[-1][1] != arm:
        seen.append((pos, arm))
print("  ARM markers in order:", " -> ".join(a for _, a in seen[:24]))

print()
print("  the first throughput line of each arm's rank-0 log:")
for arm in ("A0", "A1", "A2", "A3"):
    p = ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6" / f"{arm}_rank0.log"
    if not p.exists():
        continue
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    first = next((l for l in lines if "tok/s" in l), "")
    last = next((l for l in reversed(lines) if "tok/s" in l), "")
    f = re.search(r"step\s+(\d+)/.*tok/s\s+([\d,]+)", first)
    l = re.search(r"step\s+(\d+)/.*tok/s\s+([\d,]+)", last)
    print(f"    {arm}: first  step {f.group(1):>5}  tok/s {f.group(2):>8}"
          f"   |  last  step {l.group(1):>5}  tok/s {l.group(2):>8}")

print()
print("=" * 74)
print("2. the trainer selftest (gate G0's first clause)")
print("=" * 74)
for pat in ("selftest", "SELFTEST", "CE equality", "logits equality",
            "mask hand", "PASS"):
    for m in re.finditer(rf"[^\n]*{pat}[^\n]*", text):
        s = m.group(0).strip()
        if len(s) < 220:
            print("   ", s)

print()
print("=" * 74)
print("3. the time budget that truncated A0")
print("=" * 74)
for m in re.finditer(r"[^\n]*max_minutes[^\n]*", text):
    s = m.group(0).strip()
    if len(s) < 220:
        print("   ", s)
for m in re.finditer(r"[^\n]*time budget[^\n]*", text):
    s = m.group(0).strip()
    if len(s) < 220:
        print("   ", s)
