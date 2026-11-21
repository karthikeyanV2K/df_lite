"""How much pressure does the loop need? (the decisive check before spending quota)

The registered P6 penalty (P6_PREREG.json) is a unlikelihood term at repeated
k-gram contexts. At such a position the copy token's probability and the
penalty balance at

    p* = 1 / (1 + lambda)

so the registered primary arm (lambda=16) drives p(copy) to 0.059. The argmax
ONLY flips if the runner-up token at that position is below 0.059 - otherwise
the copy is still the argmax and the loop survives the penalty.

In natural text the runner-up is 0.069 (scripts/copy_pressure.py, 6 val
windows, k=8), so 0.059 is BELOW it and the flip is possible - but only just.
The loop, however, happens in the model's OWN output, where the copy may be
far more certain and the runner-up far weaker than in natural text. If the
runner-up in the model's own generations is below 0.059, then the registered
arm CANNOT break the loop: no matter what the penalty does to the copy
probability, the copy stays the argmax, and G1 is unreachable by design.

This script measures exactly that, on the existing checkpoints, on CPU, with
0 GPU-h:

  * the same 20 registered prompts, greedy, 200 new tokens (P6's protocol);
  * the canonical token-level copy mask (train/pretrain_ul.py copy_mask, k=8)
    over prompt+completion;
  * at every copy position inside the GENERATED text, the model's p(target)
    and the runner-up probability, from a single teacher-forced forward pass
    (causal => the same context as at generation time);
  * the lambda that the same position would need for the argmax to flip:
    lambda_needed = 1/runner_up - 1.

The same measurement on natural val text is the reference point.

Usage:
    python scripts/loop_pressure.py --ckpt <ckpt> --label craft126m
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))

THREADS = int(os.environ.get("DFLITE_THREADS", "2"))
if THREADS > 0:
    torch.set_num_threads(THREADS)
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
try:
    os.nice(5)
except (AttributeError, OSError):
    pass

from cpt_bpe import BpeCodec  # noqa: E402
from fast_sample import PROMPTS, CachedSampler, generate, load_model  # noqa: E402
from pretrain_ul import copy_mask  # noqa: E402


def loop_pressure(model, codec, prompts, max_new: int, k: int,
                  seed: int, device: str) -> dict:
    sampler = CachedSampler(model)
    rows = []
    for i, p in enumerate(prompts):
        ids = codec.encode_ids(p)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        text = generate(model, codec, p, max_new, strategy="greedy",
                        seed=seed + i, sampler=sampler)
        # regenerate the token ids (generate() returns text; redo it with the
        # same deterministic path so the ids are exact)
        gen = []
        logits = sampler.prefill(x)
        for _ in range(max_new):
            nxt = logits.argmax(dim=-1)
            gen.append(int(nxt.item()))
            logits = sampler.step(nxt)
        full = ids + gen
        row = np.asarray(full, dtype=np.int64)

        mask = copy_mask(row, k)
        # copy positions inside the GENERATED region only
        pos = [j for j in range(len(ids), len(full)) if mask[j]]
        if not pos:
            rows.append({"prompt": p, "n_copy": 0})
            continue

        # one teacher-forced forward pass over the whole sequence: causal, so
        # the logits at position j-1 are conditioned on exactly the context
        # the model had when it produced token j.
        with torch.no_grad():
            logits, _ = model(torch.tensor([full], dtype=torch.long,
                                           device=device))
        probs = torch.softmax(logits[0].float(), dim=-1)

        p_tgt, runner = [], []
        zcopy, zrunner = [], []
        for j in pos:
            z = probs[j - 1]
            tgt = int(full[j])
            pt = float(z[tgt])
            z2 = z.clone()
            z2[tgt] = -1.0
            p_tgt.append(pt)
            runner.append(float(z2.max()))
            # the LOG-space quantities, for the exact local flip simulation
            lg = torch.log(z.clamp_min(1e-30))
            zcopy.append(float(lg[tgt] - torch.logsumexp(lg, dim=-1)))
            zrunner.append(float(lg.max() if int(lg.argmax()) != tgt
                                 else torch.topk(lg, 2).values[1]
                                 - torch.logsumexp(lg, dim=-1)))
        rows.append({
            "prompt": p,
            "n_copy": len(pos),
            "p_target": p_tgt,
            "runner_up": runner,
            "logit_copy": zcopy,
            "logit_runner": zrunner,
        })

    flat_p = [v for r in rows for v in r.get("p_target", [])]
    flat_r = [v for r in rows for v in r.get("runner_up", [])]
    flat_zc = [v for r in rows for v in r.get("logit_copy", [])]
    flat_zr = [v for r in rows for v in r.get("logit_runner", [])]
    n = len(flat_p)
    if n == 0:
        return {"n_positions": 0, "rows": rows}
    p_arr = np.asarray(flat_p)
    r_arr = np.asarray(flat_r)
    lam_needed = 1.0 / np.maximum(r_arr, 1e-9) - 1.0

    # ---- the exact local flip simulation ----
    # The penalty drives the copy's probability to p* = 1/(1+lambda). In log
    # space that is a shift of the copy's logit by
    #     delta = logit(p*) - logit(p_copy)
    # and every OTHER token's probability scales by the same factor (the
    # normalisation changes, their logits do not). So the copy survives the
    # penalty - and the loop survives with it - EXACTLY when
    #     logit_copy + delta > logit_runner.
    # This is the sharpest static estimate available: it assumes the penalty
    # reaches its equilibrium at that position and leaves the rest of the
    # distribution alone.
    zc = np.asarray(flat_zc)
    zr = np.asarray(flat_zr)
    flip = {}
    for lam in (1, 4, 16, 64, 100, 256):
        p_star = 1.0 / (1.0 + lam)
        delta = math.log(p_star / (1.0 - p_star)) - zc
        survives = (zc + delta) > zr
        flip[str(lam)] = {
            "frac_copy_still_argmax": float(survives.mean()),
            "frac_flipped": float((~survives).mean()),
        }
    return {
        "n_positions": n,
        "prompts_with_copies": sum(1 for r in rows if r.get("n_copy", 0) > 0),
        "n_prompts": len(rows),
        "p_target_mean": float(p_arr.mean()),
        "p_target_median": float(np.median(p_arr)),
        "p_target_p90": float(np.percentile(p_arr, 90)),
        "runner_up_mean": float(r_arr.mean()),
        "runner_up_median": float(np.median(r_arr)),
        "runner_up_p90": float(np.percentile(r_arr, 90)),
        "frac_copy_is_argmax": float((p_arr > r_arr).mean()),
        "frac_copy_above_0.5": float((p_arr > 0.5).mean()),
        # the lambda the argmax flip needs at each position
        "lambda_needed_median": float(np.median(lam_needed)),
        "lambda_needed_p90": float(np.percentile(lam_needed, 90)),
        "lambda_needed_max": float(lam_needed.max()),
        "frac_positions_flippable_at_16": float((r_arr > 1.0 / 17.0).mean()),
        "frac_positions_flippable_at_4": float((r_arr > 1.0 / 5.0).mean()),
        "frac_positions_flippable_at_100": float((r_arr > 1.0 / 101.0).mean()),
        "local_flip_simulation": flip,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", default="model")
    ap.add_argument("--tokenizer",
                    default=str(ROOT / "kaggle/out_data/pretrain_data/tokenizer.json"))
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--seed", type=int, default=777123)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=THREADS)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    model, step = load_model(Path(args.ckpt), args.device)
    codec = BpeCodec(args.tokenizer)
    res = loop_pressure(model, codec, PROMPTS[:args.prompts], args.max_new,
                        args.k, args.seed, args.device)
    res.update({"ckpt": args.ckpt, "label": args.label, "step": step,
                "k": args.k, "max_new": args.max_new, "seed": args.seed,
                "device": args.device})
    print(f"== {args.label} (step {step}), k={args.k}, "
          f"{args.max_new} new tokens ==")
    if not res["n_positions"]:
        print("  no copy positions found")
    else:
        print(f"  copy positions in the model's own output: "
              f"{res['n_positions']} over {res['prompts_with_copies']}"
              f"/{res['n_prompts']} prompts")
        print(f"  p(target)   mean {res['p_target_mean']:.4f}  "
              f"median {res['p_target_median']:.4f}  p90 {res['p_target_p90']:.4f}")
        print(f"  runner-up   mean {res['runner_up_mean']:.4f}  "
              f"median {res['runner_up_median']:.4f}  p90 {res['runner_up_p90']:.4f}")
        print(f"  the copy IS the argmax at {res['frac_copy_is_argmax']:.1%} "
              f"of the copy positions; p>0.5 at {res['frac_copy_above_0.5']:.1%}")
        print(f"  lambda needed for the argmax to flip: median "
              f"{res['lambda_needed_median']:.1f}  p90 "
              f"{res['lambda_needed_p90']:.1f}  max {res['lambda_needed_max']:.1f}")
        print(f"  positions the argmax could flip at: lambda=4 "
              f"{res['frac_positions_flippable_at_4']:.1%}  lambda=16 "
              f"{res['frac_positions_flippable_at_16']:.1%}  lambda=100 "
              f"{res['frac_positions_flippable_at_100']:.1%}")
        print("  EXACT local flip simulation (the copy's logit shifted to "
              "p*=1/(1+lambda), everything else unchanged):")
        for lam, f in res["local_flip_simulation"].items():
            print(f"    lambda={lam:>4s}: the copy is still the argmax at "
                  f"{f['frac_copy_still_argmax']:6.1%} of the copy positions "
                  f"-> the loop survives there")
    if args.out:
        p = ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False),
                     encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
