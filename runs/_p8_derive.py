"""DERIVE P8's preregistered numbers from the checkpoints themselves.

    python runs/_p8_derive.py

Writes runs/p8_prereg_inputs.json. Every number that appears in
P8_PREREG.json must come from here, and runs/_p8_verify_prereg.py
re-derives them independently and checks the prereg's literals.

What is derived
---------------
1. The val-loss TAIL SLOPE of each model, with the standard error of the
   slope, and the projection to the P8 target step.
2. The learning rate at the SEAM, computed with the TRAINER'S OWN get_lr
   (imported, not re-implemented) so the prereg cannot drift from the code
   that will run.
3. The token arithmetic: how much of the 2B-token corpus the 45,000-step
   checkpoint has consumed, and how much the P8 target consumes.

READ-ONLY: it loads two checkpoints and writes one small JSON file.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import torch

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

# The trainer's own schedule function - imported, never re-typed.
from pretrain import get_lr  # noqa: E402

TARGET_STEP = 61035
BASE_LR = 6e-4
WARMUP = 1000
BLOCK = 1024
TOKENS_PER_STEP = 32_768          # batch 8 * accum 2 * world 2 * block 1024
CORPUS_TOKENS = 2_000_000_000     # 4,000,000,000 B of uint16

CANDS = {
    "craft126m": ROOT / "kaggle" / "out_p4_s3_v4" / "dflite" / "runs"
                / "lm126m_craft" / "ckpt.pt",
    "base44m": ROOT / "kaggle" / "out_s2" / "dflite" / "runs"
               / "lm44m_s1" / "ckpt.pt",
}


def ols(xs: list[float], ys: list[float]) -> dict:
    """OLS slope with its standard error, and the fitted value at x_end."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    resid = [y - (a + b * x) for x, y in zip(xs, ys)]
    dof = max(1, n - 2)
    s2 = sum(r * r for r in resid) / dof
    se = math.sqrt(s2 / sxx) if sxx else 0.0
    return {
        "n": n,
        "slope_per_step": b,
        "slope_per_1k": b * 1000.0,
        "slope_se_per_step": se,
        "slope_se_per_1k": se * 1000.0,
        "fitted_at_last_x": a + b * xs[-1],
        "residual_sd": math.sqrt(s2),
        "r2": (1.0 - sum(r * r for r in resid)
               / sum((y - my) ** 2 for y in ys)) if n > 1 else 0.0,
    }


def main() -> int:
    out: dict = {
        "target_step": TARGET_STEP,
        "base_lr": BASE_LR,
        "warmup": WARMUP,
        "tokens_per_step": TOKENS_PER_STEP,
        "corpus_tokens": CORPUS_TOKENS,
        "seam_lr": {
            str(s): get_lr(s, TARGET_STEP, BASE_LR, WARMUP)
            for s in (0, 999, 1000, 44_999, 45_000, 45_001, 46_000,
                      55_000, TARGET_STEP - 1, TARGET_STEP)
        },
        "lr_at_45000_for_61000": get_lr(45_000, 61_000, BASE_LR, WARMUP),
        "lr_at_45000_for_45000": get_lr(45_000, 45_000, BASE_LR, WARMUP),
        "models": {},
    }
    out["lr_ratio_seam_over_floor"] = (
        out["seam_lr"]["45000"] / out["lr_at_45000_for_45000"])

    print("=" * 84)
    print("P8 DERIVED INPUTS (the only source for P8_PREREG.json)")
    print("=" * 84)
    print(f"target step {TARGET_STEP}  tokens/step {TOKENS_PER_STEP:,}")
    print(f"seam LR at step 45,000 = {out['seam_lr']['45000']:.6e} "
          f"(floor of a finished 45,000-step cosine = "
          f"{out['lr_at_45000_for_45000']:.6e}; ratio "
          f"{out['lr_ratio_seam_over_floor']:.3f}x)")
    print(f"LR at step 45,001 = {out['seam_lr']['45001']:.6e}, "
          f"at {TARGET_STEP} = {out['seam_lr'][str(TARGET_STEP)]:.6e}")

    for name, path in CANDS.items():
        if not path.exists():
            print(f"{name}: MISSING {path}")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck.get("config") or {}
        m = ck.get("metrics") or []
        step = int(ck.get("step", 0))
        fvl = float(ck.get("final_val_loss", float("nan")))
        pts = [(int(p["step"]), float(p["val_loss"])) for p in m
               if "step" in p and "val_loss" in p]
        # The PRE-SEAM REFERENCE for gate G7 must come from the SAME
        # estimator as the post-seam points: the trainer's own metrics
        # trajectory. final_val_loss is a DIFFERENT measurement (a fresh
        # evaluation at the end of the run, on windows drawn from the
        # training rng), and it differs from the metrics' value at the same
        # step by ~0.05 nats - which would look exactly like a restart bump.
        pre_seam = next((v for s, v in pts if s == step), None)
        k = max(8, len(pts) // 4)
        tail = pts[-k:]
        fit = ols([float(s) for s, _ in tail], [v for _, v in tail])
        d_steps = TARGET_STEP - step
        proj = fit["fitted_at_last_x"] + fit["slope_per_step"] * d_steps
        lo = (fit["fitted_at_last_x"]
              + (fit["slope_per_step"] - 2 * fit["slope_se_per_step"]) * d_steps)
        hi = (fit["fitted_at_last_x"]
              + (fit["slope_per_step"] + 2 * fit["slope_se_per_step"]) * d_steps)
        out["models"][name] = {
            "ckpt": str(path.relative_to(ROOT)),
            "step": step,
            "final_val_loss": fvl,
            "n_evals": len(pts),
            "tail_points": k,
            "tail_first_step": tail[0][0],
            "tail_last_step": tail[-1][0],
            "metrics_keys": sorted(m[0].keys()) if m else [],
            "pre_seam_metric_val_loss": pre_seam,
            "pre_seam_vs_final_val_loss_gap": (
                (pre_seam - fvl) if pre_seam is not None else None),
            **fit,
            "projected_val_loss_at_target": proj,
            "projected_lo_2se": lo,
            "projected_hi_2se": hi,
            "projected_delta": proj - fvl,
            "tokens_seen": step * TOKENS_PER_STEP,
            "fraction_of_corpus": step * TOKENS_PER_STEP / CORPUS_TOKENS,
        }
        e = out["models"][name]
        print()
        print(f"{name}: step {step}  final_val_loss {fvl:.6f}  "
              f"metrics {len(pts)} (keys {e['metrics_keys']})")
        print(f"   tail [{e['tail_first_step']}..{e['tail_last_step']}] "
              f"{k} points: slope {fit['slope_per_1k']:+.4f} +/- "
              f"{fit['slope_se_per_1k']:.4f} nats/1k  R2 {fit['r2']:.4f}")
        print(f"   projected at step {TARGET_STEP}: {proj:.4f} "
              f"(2se band {lo:.4f}..{hi:.4f})  delta {proj - fvl:+.4f} nats")
        print(f"   tokens seen {e['tokens_seen']:,} = "
              f"{e['fraction_of_corpus'] * 100:.2f}% of the corpus")
        print(f"   PRE-SEAM REFERENCE (metrics at step {step}) = {pre_seam}  "
              f"(final_val_loss {fvl} differs by "
              f"{e['pre_seam_vs_final_val_loss_gap']:+.4f} - different "
              f"estimator, do not mix them)")
        del ck

    t_target = TARGET_STEP * TOKENS_PER_STEP
    out["target_tokens"] = t_target
    out["target_fraction_of_corpus"] = t_target / CORPUS_TOKENS
    out["extra_tokens"] = t_target - 45_000 * TOKENS_PER_STEP
    print()
    print(f"target tokens {t_target:,} = "
          f"{out['target_fraction_of_corpus'] * 100:.4f}% of the corpus "
          f"(extra {out['extra_tokens']:,})")

    p = ROOT / "runs" / "p8_prereg_inputs.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
