"""Locate a HEALTHY training loss series to calibrate the divergence detector.

The df_lite P4 craft run is the control: it trained fine. Its session logs
are Kaggle notebook logs (JSON-ish lines). This extracts the loss series
from several candidate logs.

Note the two formats:
  df_lite    "step     20/120 loss 9.8591 lr 1.20e-05 tok/s 9,348"   (padded)
  deltakeep  "18:08:07   step 140/5444 loss 6.1627 lr 1.56e-04 ..."     (timestamped)

Read-only.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
KAG = ROOT / "kaggle"
RE = re.compile(r"step\s+(\d+)/(\d+)\s+loss\s+([\d.]+)")


def log_text(path):
    t = path.read_text(encoding="utf-8", errors="replace")
    chunks = []
    for line in t.splitlines():
        s = line.strip().lstrip(",")
        if not s.startswith("{"):
            continue
        try:
            o = json.loads(s)
        except Exception:
            continue
        d = o.get("data")
        if isinstance(d, str):
            chunks.append(d)
    return "".join(chunks) if chunks else t


for p in sorted(KAG.rglob("*.log")):
    if p.stat().st_size < 5000:
        continue
    t = log_text(p)
    hits = RE.findall(t)
    if len(hits) < 50:
        continue
    steps = [int(h[0]) for h in hits]
    losses = [float(h[2]) for h in hits]
    total = int(hits[0][1])
    rel = p.relative_to(KAG)
    print(f"{str(rel):60s} {len(hits):5d} lines  total_steps={total:>7}  "
          f"first={losses[0]:8.3f} last={losses[-1]:8.3f} "
          f"min={min(losses):8.3f} max={max(losses):8.3f}")
    # the first few steps where the running value rose above the running min
    best = min(losses)
    for i, (s, v) in enumerate(zip(steps, losses)):
        if v > best + 0.5:
            print(f"      first >min+0.5 at line {i} step {s}: {v:.3f} "
                  f"(min so far {best:.3f})")
            break
        best = min(best, v)
