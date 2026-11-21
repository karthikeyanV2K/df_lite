"""How much probability does the model put on copying a repeated k-gram?

Calibration input for P6 (registered BEFORE any GPU spend). The unlikelihood
penalty that P6 will train has one knob that matters most: lambda, the weight
of -log(1 - p(target)) at "copy positions" (positions where the k-gram ending
there already occurred earlier in the window).

At such a position the model is asked, by the loss, to put mass on a token it
has already produced. The penalty's equilibrium probability for that token is
p* = 1/(1+lambda) (balancing CE against unlikelihood), and the penalty's force
exceeds the CE pull once p > 1/(1+lambda). So the useful calibration is:

  * what is p(target) at copy positions today (how hard the model pushes)?
  * how often is the copied token the model's GREEDY choice (would the argmax
    flip if p were lowered)?
  * what is the margin to the runner-up (how much lowering is needed)?

Usage:
    python scripts/copy_pressure.py --ckpt <ckpt.pt> --windows 8 \
        --ks 4 8 16 --out data/curves/copy_pressure_craft.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))

from model.gpt import GPT, GPTConfig  # noqa: E402
from pretrain_ul import copy_mask  # noqa: E402


def load_model(ckpt: Path, device: str = "cpu") -> tuple[GPT, dict]:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model = model.to(device)
    model.eval()
    return model, ck


@torch.no_grad()
def window_stats(model: GPT, row: np.ndarray, ks: list[int],
                 device: str) -> dict:
    x = torch.from_numpy(row[None, :].astype(np.int64)).to(device)
    logits, _ = model(x)
    probs = torch.softmax(logits[0].float(), dim=-1)          # (T, V)
    tgt = x[0, 1:]                                             # token at pos t+1
    top_p, top_i = probs.max(dim=-1)
    out: dict = {}
    for k in ks:
        # mask is over END positions i (inclusive): the k-gram ending at i.
        # The target at prediction position j is row[j+1], so the aligned
        # mask for the targets is mask[1:].
        m_all = torch.from_numpy(copy_mask(row, k)).to(device)
        m = m_all[1:]                                   # aligned with tgt
        if not bool(m.any()):
            out[str(k)] = {"n": 0}
            continue
        p_tgt = probs[:-1].gather(1, tgt.unsqueeze(1)).squeeze(1)   # p(target)
        p_tgt = p_tgt[m]
        # NB: both operands must stay 1-D here. `top_i[:-1] == tgt.unsqueeze(1)`
        # broadcasts to a (T-1, T-1) MATRIX and silently averages the wrong
        # axis (that bug reported greedy_is_copy_rate = 0.005 while the model
        # actually picks the copied token ~100% of the time).
        is_top = (top_i[:-1] == tgt)[m]
        # runner-up probability among the tokens that are NOT the target
        masked = probs[:-1].clone()
        masked.scatter_(1, tgt.unsqueeze(1), -1.0)
        runner = masked.max(dim=-1).values[m]
        out[str(k)] = {
            "n": int(m.sum()),
            "p_target_mean": float(p_tgt.mean()),
            "p_target_median": float(p_tgt.median()),
            "p_target_p90": float(torch.quantile(p_tgt.float(), 0.9)),
            "greedy_is_copy_rate": float(is_top.float().mean()),
            "runner_up_mean": float(runner.mean()),
            "margin_mean": float((p_tgt - runner).mean()),
            "p_target_over_runner_mean": float((p_tgt / runner.clamp_min(1e-12)).mean()),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", default="model")
    ap.add_argument("--val_bin", default=str(ROOT / "kaggle/out_data/pretrain_data/val.bin"))
    ap.add_argument("--train_bin", default=str(ROOT / "kaggle/out_data/pretrain_data/train.bin"))
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, ck = load_model(Path(args.ckpt), args.device)
    rng = np.random.default_rng(args.seed)

    def sample(path: str, n: int) -> list[np.ndarray]:
        corpus = np.memmap(path, dtype=np.uint16, mode="r")
        hi = len(corpus) - args.block - 1
        starts = rng.integers(0, hi, size=n)
        return [np.asarray(corpus[s:s + args.block]).astype(np.int64) for s in starts]

    rows = sample(args.val_bin, args.windows)
    per_window = [window_stats(model, r, args.ks, args.device) for r in rows]

    agg: dict = {}
    for k in args.ks:
        key = str(k)
        vals = [w[key] for w in per_window if w[key].get("n", 0) > 0]
        if not vals:
            continue
        agg[key] = {
            "n_positions": int(sum(v["n"] for v in vals)),
            "p_target_mean": float(np.mean([v["p_target_mean"] for v in vals])),
            "p_target_median": float(np.mean([v["p_target_median"] for v in vals])),
            "greedy_is_copy_rate": float(np.mean([v["greedy_is_copy_rate"] for v in vals])),
            "runner_up_mean": float(np.mean([v["runner_up_mean"] for v in vals])),
            "margin_mean": float(np.mean([v["margin_mean"] for v in vals])),
        }

    print(f"== {args.label} (step {ck.get('step')}) ==")
    print(f"{'k':>3} | {'n pos':>7} {'p(tgt)':>8} {'p med':>7} {'greedy=copy':>12} "
          f"{'runner-up':>9} {'margin':>8}")
    for k in args.ks:
        a = agg.get(str(k))
        if not a:
            continue
        print(f"{k:>3} | {a['n_positions']:>7} {a['p_target_mean']:>8.4f} "
              f"{a['p_target_median']:>7.4f} {a['greedy_is_copy_rate']:>12.3f} "
              f"{a['runner_up_mean']:>9.4f} {a['margin_mean']:>8.4f}")

    if args.out:
        p = ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"ckpt": args.ckpt, "label": args.label,
                                 "step": ck.get("step"), "seed": args.seed,
                                 "windows": args.windows, "ks": args.ks,
                                 "agg": agg, "per_window": per_window},
                                indent=2), encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
