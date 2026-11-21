"""
Explain the P0.4 val -> test gap at k=0 by matching the val split's distribution.

The P0.4 test split is base-10, all-3-carry (the hardest stratum). The val split
is the natural all-bases mix, which includes low bases where the bare-prompt mode
is far more accurate. This script computes k=0 accuracy on the val split
restricted to the TEST distribution (base 10, 3 carried columns) and compares it
with the same model's k=0 score on the test split.

If the restricted-val score matches the test score, the val/test gap is a
distribution-mix artifact and not a sign of train/test mismatch.

Exploratory (post-hoc, val-only rows). Usage:
  python scripts/p04_val_matched.py --data data/p04_xfer --out runs/p04_val_matched.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from p03_eval import predict  # noqa: E402


def carries_of(r: dict) -> int:
    m = r["meta"]
    return m.get("carries", m.get("n_carries", -1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/p04_xfer")
    ap.add_argument("--out", default="runs/p04_val_matched.json")
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()

    rows = [json.loads(l) for l in (Path(args.data) / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    k0 = [r for r in rows if r["meta"]["n_demos"] == 0]
    matched = [r for r in k0 if r["meta"]["base"] == 10 and carries_of(r) == 3]
    print(f"val k=0 rows: {len(k0)}   base-10 & 3-carry (test-matched): {len(matched)}")

    out = {"n_val_k0": len(k0), "n_val_k0_test_matched": len(matched), "per_seed": {}}
    for s in (1337, 2024, 7):
        ckpt = Path(f"runs/p04_cpt_s{s}/ckpt.pt")
        if not ckpt.exists():
            continue
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        c2i = {c: i for i, c in enumerate(ck["chars"])}
        i2c = {i: c for i, c in enumerate(ck["chars"])}
        newline = c2i.get("\n")

        def score(rs):
            ok = 0
            for r in rs:
                ok += int(predict(model, c2i, i2c, r["prompt"], newline) == r["answer"])
            return ok / len(rs) if rs else None

        rec = {
            "val_k0_all_bases": round(score(k0[: args.n]), 4),
            "val_k0_test_matched": round(score(matched), 4) if matched else None,
            "n_matched_scored": len(matched),
        }
        out["per_seed"][f"s{s}"] = rec
        print(f"  s{s:<5} val k=0 (all bases) {rec['val_k0_all_bases']:.4f}   "
              f"val k=0 (base-10, 3-carry) {rec['val_k0_test_matched']:.4f}  "
              f"(n={rec['n_matched_scored']})")

    # test-side numbers for reference (from the one-shot test read)
    out["test_k0_per_seed"] = {"s1337": 0.034, "s2024": 0.046, "s7": 0.096}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
