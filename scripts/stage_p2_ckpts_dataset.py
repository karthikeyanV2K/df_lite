"""Stage the Phase-2 checkpoints for the read kernel (amendment A4 provenance).

Kernel `p2-seed-31415` (v1) completed ALL of its training -- gate PASS 3/3,
base + both arms at their registered step counts -- and then failed in a
DISPLAY cell (a NameError in a summary print). Errored kernels cannot be
attached as kernel inputs, so its three checkpoints are exported here as a
flat Kaggle dataset together with a manifest that records:

  - the sha256 of EVERY one of the 9 Phase-2 checkpoints (the 3 exported here
    plus the 6 that the `p2-arms` kernel output carries), and
  - each one's provenance (which kernel produced it, its step count).

The read kernel verifies every hash before it scores anything, so the one-shot
read is guaranteed to run on exactly the checkpoints these two kernels
produced -- no substitute, no re-encode, no accident.

Usage:
    python scripts/stage_p2_ckpts_dataset.py
    python -m kaggle datasets create -p kaggle/push_p2_ckpts
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "kaggle/push_p2_ckpts"

# logical name -> (local path, producer, on-disk dir name in the p2-arms output)
S31415 = [
    ("base_s31415", ROOT / "kaggle/out_p2_seed31415/dflite/runs/observe1_s31415_12m/ckpt.pt",
     "kernel karthikeyanv2k/p2-seed-31415 v1 (base, 15000 steps)"),
    ("p2_h4_cpt_s31415", ROOT / "kaggle/out_p2_seed31415/dflite/runs/p2_h4_cpt_s31415/ckpt.pt",
     "kernel karthikeyanv2k/p2-seed-31415 v1 (h4/d1 arm, 5000 steps)"),
    ("p2_h6_cpt_s31415", ROOT / "kaggle/out_p2_seed31415/dflite/runs/p2_h6_cpt_s31415/ckpt.pt",
     "kernel karthikeyanv2k/p2-seed-31415 v1 (h6/d0 arm, 5000 steps)"),
]
ARMS_KERNEL = [
    ("base_s27182", "kaggle/out_p2_arms/dflite/runs/observe1_s27182_12m/ckpt.pt",
     "kernel karthikeyanv2k/p2-bases-seeds-27182-and-16180 (base, 15000 steps)"),
    ("base_s16180", "kaggle/out_p2_arms/dflite/runs/observe1_s16180_12m/ckpt.pt",
     "kernel karthikeyanv2k/p2-bases-seeds-27182-and-16180 (base, 15000 steps)"),
    ("p2_h4_cpt_s27182", "kaggle/out_p2_arms/dflite/runs/p2_h4_cpt_s27182/ckpt.pt",
     "kernel karthikeyanv2k/p2-arms v2 (h4/d1 arm, 5000 steps)"),
    ("p2_h6_cpt_s27182", "kaggle/out_p2_arms/dflite/runs/p2_h6_cpt_s27182/ckpt.pt",
     "kernel karthikeyanv2k/p2-arms v2 (h6/d0 arm, 5000 steps)"),
    ("p2_h4_cpt_s16180", "kaggle/out_p2_arms/dflite/runs/p2_h4_cpt_s16180/ckpt.pt",
     "kernel karthikeyanv2k/p2-arms v2 (h4/d1 arm, 5000 steps)"),
    ("p2_h6_cpt_s16180", "kaggle/out_p2_arms/dflite/runs/p2_h6_cpt_s16180/ckpt.pt",
     "kernel karthikeyanv2k/p2-arms v2 (h6/d0 arm, 5000 steps)"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def step_of(path: Path) -> int:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    step = int(blob.get("step", -1))
    del blob
    return step


def main() -> None:
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)

    entries: dict[str, dict] = {}
    for name, path, producer in S31415:
        if not path.exists():
            raise SystemExit(f"missing checkpoint: {path}")
        flat = DST / f"{name}.pt"
        shutil.copy2(path, flat)
        entries[name] = {"sha256": sha256_file(flat), "producer": producer,
                         "step": step_of(flat), "bytes": flat.stat().st_size,
                         "exported_in_this_dataset": True}
        print(f"  {name:20s} step {entries[name]['step']:6d}  "
              f"{entries[name]['bytes'] / 1e6:6.1f} MB  {sha256_file(flat)[:16]}...")

    for name, rel, producer in ARMS_KERNEL:
        path = ROOT / rel
        if not path.exists():
            raise SystemExit(f"missing checkpoint: {path}")
        entries[name] = {"sha256": sha256_file(path), "producer": producer,
                         "step": step_of(path), "bytes": path.stat().st_size,
                         "exported_in_this_dataset": False,
                         "note": "carried by the karthikeyanv2k/p2-arms kernel "
                                 "output attached to the read kernel"}

    (DST / "manifest.json").write_text(json.dumps({
        "purpose": "the 9 Phase-2 checkpoints, hash-pinned for the one-shot read",
        "checkpoints": entries,
        "note": "the read kernel verifies every sha256 before scoring; a "
                "mismatch aborts the read before any row is scored",
    }, indent=2), encoding="utf-8")

    (DST / "dataset-metadata.json").write_text(json.dumps({
        "title": "P2 seed31415 checkpoints",
        "id": "karthikeyanv2k/p2-seed31415-ckpts",
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=1), encoding="utf-8")

    total = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file())
    print(f"\nstaged {len(entries)} manifest entries, "
          f"{total / 1e6:.1f} MB of files -> {DST}")


if __name__ == "__main__":
    main()
