"""READ-ONLY: identify the canonical 45,000-step checkpoints for P8.

P8 must resume the SAME models P4 compared, not a session snapshot. The
P4 read session reported craft 3.2787 / base 3.5340; the trainer's own
`final_val_loss` field is computed on a different number of val batches,
so the two numbers are NOT the same measurement. This prints, for every
candidate, the step, the trainer's own final_val_loss, the metrics tail
and the sha256 of the file - so the right pair is chosen by evidence.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

import torch

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]

CANDS = [
    ("craft s1_v7", "kaggle/out_p4_s1_v7/dflite/runs/lm126m_craft/ckpt.pt"),
    ("craft s3_v4", "kaggle/out_p4_s3_v4/dflite/runs/lm126m_craft/ckpt.pt"),
    ("craft s1_v3 probe_1gpu", "kaggle/out_p4_s1_v3/dflite/runs/probe_1gpu/ckpt.pt"),
    ("base out_s1", "kaggle/out_s1/dflite/runs/lm44m_s1/ckpt.pt"),
    ("base out_s2", "kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt"),
    ("base s2_probe", "kaggle/out_lm44m_s2_probe/dflite/runs/lm44m_s1/ckpt.pt"),
]


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    for label, rel in CANDS:
        p = ROOT / rel
        if not p.exists():
            print(f"{label:24s} MISSING")
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("config") or {}
        m = ck.get("metrics") or []
        pts = [(int(x["step"]), float(x["val_loss"])) for x in m
               if "step" in x and "val_loss" in x]
        print(f"{label:24s} step={ck.get('step')} "
              f"fvl={ck.get('final_val_loss')} n_evals={len(pts)} "
              f"{cfg.get('n_layer')}L/{cfg.get('n_head')}H/{cfg.get('n_embd')}d")
        if pts:
            print(f"{'':24s}   tail: " +
                  "  ".join(f"{s}:{v:.4f}" for s, v in pts[-4:]))
        print(f"{'':24s}   keys: {sorted(ck.keys())}")
        print(f"{'':24s}   sha256: {sha256(p)[:32]}...  size {p.stat().st_size}")
        del ck
    return 0


if __name__ == "__main__":
    sys.exit(main())
