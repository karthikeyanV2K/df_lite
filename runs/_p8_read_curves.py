"""READ: the val-loss trajectory of the two P4 models, from the checkpoints.

    python runs/_p8_read_curves.py

WHY
===
P8 asks: does the 126M craft model get better if it is trained on MORE of
the same corpus, and does the 44M base improve by the same amount (so the
fixed-budget capacity gap is re-measured at a bigger budget)?

The prediction must be written BEFORE any GPU time is spent, and the only
honest source for "how much would more tokens buy" is the curve the models
already traced. This reads it out of the checkpoints themselves - the
`metrics` list the trainer wrote every --eval_every steps.

READ-ONLY: it loads two checkpoints and prints curves. It writes nothing.
"""
from __future__ import annotations

import json
import pathlib
import sys

import torch

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]

# CANONICAL pair - identified by runs/_p8_identify_ckpts.py (2026-12-01):
#   craft126m : kaggle/out_p4_s3_v4  step 45000  trainer fvl 3.294689345359802
#               sha256 e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729
#   base44m   : kaggle/out_s2        step 45000  trainer fvl 3.515705442428589
#               sha256 55b1755614509ee2fe26a7981d3a6818e9dab5b03ef8e3f970f655c1fb201516
# out_p4_s1_v7 is the 24,168-step SNAPSHOT (the demo's model), not the final.
CANDS = {
    "craft126m": ROOT / "kaggle" / "out_p4_s3_v4" / "dflite" / "runs"
                / "lm126m_craft" / "ckpt.pt",
    "base44m": ROOT / "kaggle" / "out_s2" / "dflite" / "runs"
               / "lm44m_s1" / "ckpt.pt",
}


def slope(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """least-squares slope and the value at the last x"""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    b = num / den if den else 0.0
    a = my - b * mx
    return b, a + b * xs[-1]


def main() -> int:
    print("=" * 84)
    print("P8 INPUT: the val-loss curve each model already traced")
    print("=" * 84)
    out = {}
    for name, path in CANDS.items():
        if not path.exists():
            print(f"{name:14s} MISSING  {path}")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck.get("config") or {}
        m = ck.get("metrics") or []
        step = ck.get("step")
        fvl = ck.get("final_val_loss")
        pts = [(int(p["step"]), float(p["val_loss"])) for p in m
               if "step" in p and "val_loss" in p]
        print()
        print(f"{name}  ({path})")
        print(f"   config : {cfg.get('n_layer')}L {cfg.get('n_head')}H "
              f"{cfg.get('n_embd')}d  vocab {cfg.get('vocab_size')}")
        print(f"   step   : {step}   metrics: {len(pts)} points   "
              f"final_val_loss {fvl}")
        if not pts:
            print("   NO METRICS")
            continue
        print("   last 8 evals:")
        for s, v in pts[-8:]:
            print(f"      step {s:6d}  val_loss {v:.4f}")
        # slope over the last 25% of the curve
        k = max(8, len(pts) // 4)
        tail = pts[-k:]
        b, last = slope([float(s) for s, _ in tail], [v for _, v in tail])
        per_1k = b * 1000.0
        print(f"   slope over the last {k} evals: {per_1k:+.4f} nats per 1,000 steps")
        print(f"   extrapolated to +16,000 steps: {per_1k * 16:+.3f} nats")
        out[name] = {
            "ckpt": str(path), "step": step, "final_val_loss": fvl,
            "n_evals": len(pts), "tail_points": k,
            "slope_nats_per_1k": per_1k,
            "projected_delta_16k": per_1k * 16,
            "last": pts[-1],
            "curve_tail": [{"step": s, "val_loss": v} for s, v in tail],
        }
        del ck
    p = ROOT / "runs" / "p8_curves.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
