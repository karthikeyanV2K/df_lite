"""P5 addendum A2 (exploratory): one-head-at-a-time ablation.

The registered read (eval/p5_induction.py) ablates the top-3 heads jointly.
This script asks the follow-up question - serial or redundant - by zeroing each
top head ALONE, on the same 128 random sequences with the same seed.

It does not modify the registered read and registers no verdict (see
P5_PREREG.json A2).

Usage:
    python scripts/p5_single_head.py --read runs/p5/craft126m.json \
        --ckpt <ckpt.pt> --out runs/p5/craft126m_single.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.p5_induction import load_model, make_sequences, run_family  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", type=Path, required=True, help="the registered JSON")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n_seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    t0 = time.time()

    reg = json.loads(args.read.read_text(encoding="utf-8"))
    L = reg["L"]
    seed = reg["seed"]
    model, meta = load_model(args.ckpt, random_init=False, seed=seed)
    seqs = make_sequences("random", args.n_seq, L, model.cfg.vocab_size, seed, None)

    base = run_family(model, seqs, L, args.batch)
    base_gain = base["gain"]
    base_acc = float(np.mean(base["per_seq_acc1"]))
    rows = []
    for h in reg["top_heads"]:
        li, hi = h["layer"], h["head"]
        r = run_family(model, seqs, L, args.batch, ablate={li: [hi]})
        acc = float(np.mean(r["per_seq_acc1"]))
        rows.append({
            "layer": li, "head": hi, "excess": h["excess"],
            "gain": r["gain"], "acc1": acc,
            "rel_gain_drop": (base_gain - r["gain"]) / base_gain,
            "acc_drop_pp": (base_acc - acc) * 100.0,
        })
        print(f"  L{li}H{hi}: gain {r['gain']:+.3f} "
              f"({rows[-1]['rel_gain_drop']:+.1%} of {base_gain:.2f}), "
              f"acc1 {acc:.4f} ({rows[-1]['acc_drop_pp']:+.1f} pp)", flush=True)

    out = {"label": reg["label"], "ckpt": str(args.ckpt),
           "n_seq": args.n_seq, "seed": seed, "L": L,
           "baseline": {"gain": base_gain, "acc1": base_acc},
           "single": rows,
           "wall_s": time.time() - t0,
           "joint": (reg.get("ablation", {}).get("top", {}).get("families", {})
                     .get("random", {}).get("gain"))}
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
