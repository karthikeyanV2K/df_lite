"""Copy the Kaggle Phase-2 arm checkpoints into the local runs/ tree and
verify every Phase-2 checkpoint's step count and final metrics.

This is a FILE MOVE, not an experiment: it places the artefacts that kernel
`p2-arms` produced under the paths the local read expects, and it prints an
inventory so the read can never silently use a half-trained checkpoint.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_ARMS = ROOT / "kaggle/out_p2_arms/dflite/runs"
SEEDS = (31415, 27182, 16180)
ARMS = ("h4", "h6")


def copy_arms() -> list[str]:
    copied: list[str] = []
    for seed in (27182, 16180):
        for arm in ARMS:
            src = KAGGLE_ARMS / f"p2_{arm}_cpt_s{seed}"
            if not src.exists():
                print(f"  MISSING upstream: {src}")
                continue
            dst = ROOT / "runs" / f"p2_{arm}_cpt_s{seed}"
            dst.mkdir(parents=True, exist_ok=True)
            for name in ("ckpt.pt", "metrics.json"):
                s = src / name
                if s.exists():
                    shutil.copy2(s, dst / name)
            copied.append(str(dst.relative_to(ROOT)))
            print(f"  copied {src.name} -> {dst}")
    return copied


def inventory() -> list[tuple]:
    rows: list[tuple] = []
    for seed in SEEDS:
        specs = [(f"base_s{seed}", ROOT / f"runs/observe1_s{seed}_12m/ckpt.pt")]
        for arm in ARMS:
            specs.append((f"p2_{arm}_cpt_s{seed}",
                          ROOT / f"runs/p2_{arm}_cpt_s{seed}/ckpt.pt"))
        for tag, path in specs:
            if not path.exists():
                rows.append((tag, "MISSING", "", ""))
                continue
            ck = torch.load(path, map_location="cpu", weights_only=False)
            mfile = path.parent / "metrics.json"
            last = {}
            if mfile.exists():
                m = json.loads(mfile.read_text(encoding="utf-8"))
                last = m[-1] if m else {}
            rows.append((tag,
                         ck.get("step"),
                         last.get("h4_val_exact", last.get("task_val_exact", "")),
                         last.get("replay_val_exact", last.get("english_val_loss", ""))))
    return rows


def main() -> None:
    print("== copying the Kaggle arms into runs/ ==")
    copy_arms()
    print("\n== Phase-2 checkpoint inventory ==")
    print(f"{'checkpoint':24s} {'step':>8s} {'val_exact':>10s} {'replay/english':>15s}")
    bad: list[str] = []
    for tag, step, val, other in inventory():
        print(f"{tag:24s} {str(step):>8s} {str(val):>10s} {str(other):>15s}")
        if tag.startswith("base_"):
            if step != 15000:
                bad.append(f"{tag}: step {step} != 15000")
        else:
            if step != 5000:
                bad.append(f"{tag}: step {step} != 5000")
    if bad:
        print("\nPROBLEM:")
        for b in bad:
            print("  " + b)
        raise SystemExit(1)
    print("\nall 9 checkpoints are at their registered step counts")


if __name__ == "__main__":
    main()
