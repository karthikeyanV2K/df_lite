"""Review helper: read CPT run metadata and check pilot/final checkpoint identity."""
import hashlib
import json
from pathlib import Path

import torch

runs = [
    "h4_cpt_pilot5e4",
    "h4_cpt_s1337",
    "h4_cpt_s2024",
    "h4_cpt_s7",
    "h5_cpt_pilot",
    "h5_cpt_pilot5k",
    "h5_cpt_s1337",
    "h5_cpt_s2024",
    "h5_cpt_s7",
    "h6_cpt_pilot",
    "h6_cpt_s1337",
    "h6_cpt_s2024",
    "h6_cpt_s7",
]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


for r in runs:
    p = Path("runs") / r / "ckpt.pt"
    if not p.exists():
        print(r, "MISSING")
        continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    meta = ck.get("cpt", {})
    print("=" * 70)
    print(r, "file", digest(p), "step", ck.get("step"))
    for key in ["ckpt", "h4", "replay", "steps", "batch_size", "lr", "replay_frac", "seed", "save_every"]:
        if key in meta:
            print("   %-12s %s" % (key, meta[key]))
    mp = Path("runs") / r / "metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        print("   metrics rows", len(m), "last", m[-1] if m else None)
