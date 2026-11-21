"""
P0.4 analysis: k=0-inclusive CPT k-curve and the registered three-way verdict.

Reads runs/p04_eval/*.json and reports, per seed:

  base_k6, k=0..6, indist, retention, k6_wrong, k6_zeros
  the H6 reference k-curve on the same fresh rows

Registered verdict (P04_PREREG.json -> gates):
  cpt_k0 >= 0.80                         -> binding_retired   (demos not necessary)
  cpt_k0 <= 0.20 AND cpt_k1 >= 0.60      -> binding_survives  (demos remain necessary)
  otherwise                              -> partial

Every gate is also evaluated per seed (replication rule: holds on >= 2/3 seeds).
Row-level 95% binomial CIs are reported for the primary endpoint (k=0).

Usage:
  python scripts/p04_analyze.py --eval_dir runs/p04_eval --out runs/p04_analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

T2 = 4.303


def load_models(eval_dir: Path) -> dict:
    models = {}
    for p in sorted(eval_dir.glob("*.json")):
        blob = json.loads(p.read_text(encoding="utf-8"))
        for name, m in blob.get("models", {}).items():
            models[name] = m["results"]
    return models


def binom_ci(p: float, n: int) -> list:
    """Wilson-free normal-approximation 95% CI, clipped to [0, 1]."""
    if not n:
        return [None, None]
    se = math.sqrt(max(p * (1 - p), 1e-12) / n)
    return [round(max(0.0, p - 1.96 * se), 4), round(min(1.0, p + 1.96 * se), 4)]


def seed_ci(vals: list) -> list:
    if len(vals) < 2:
        return [None, None]
    half = T2 * stdev(vals) / math.sqrt(len(vals))
    return [round(mean(vals) - half, 4), round(mean(vals) + half, 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="runs/p04_eval")
    ap.add_argument("--out", default="runs/p04_analysis.json")
    args = ap.parse_args()

    models = load_models(Path(args.eval_dir))
    seeds = sorted({n.split("_")[-1] for n in models if n.startswith("p04_")})
    print("models:", sorted(models))
    print("seeds:", seeds)
    if not seeds:
        raise SystemExit("no p04 models found")

    out: dict = {"curve": {}, "base": {}, "sanity": {}, "gates": {}, "per_seed_gates": {}}

    # ---------- k-curve ----------
    print("\n=== k-curve (exact match, n=500 per cell) ===")
    print(f"{'model':<10}{'seed':<7}" + "".join(f"{'k' + str(k):>8}" for k in range(7))
          + f"{'indist':>8}{'reten':>8}{'wrong':>8}{'zeros':>8}")
    for fam in ("p04", "h6p04"):
        for s in seeds:
            name = f"{fam}_{s}"
            if name not in models:
                continue
            m = models[name]
            curve = [m[f"k{k}"]["exact"] for k in range(7)]
            ns = [m[f"k{k}"].get("n") for k in range(7)]
            rec = {
                "curve": curve, "n": ns,
                "indist": m["indist"]["exact"] if "indist" in m else None,
                "retention": m["retention"]["exact"] if "retention" in m else None,
                "k6_wrong": m["k6_wrong"]["exact"] if "k6_wrong" in m else None,
                "k6_zeros": m["k6_zeros"]["exact"] if "k6_zeros" in m else None,
            }
            out["curve"][name] = rec
            fmt = lambda x: f"{x:>8.3f}" if isinstance(x, (int, float)) else f"{'-':>8}"
            print(f"{fam:<10}{s:<7}" + "".join(f"{v:>8.3f}" for v in curve)
                  + fmt(rec["indist"]) + fmt(rec["retention"])
                  + fmt(rec["k6_wrong"]) + fmt(rec["k6_zeros"]))

    # ---------- base control ----------
    print("\n=== base control (frozen pre-CPT checkpoint) ===")
    for s in seeds:
        name = f"base_{s}"
        if name in models:
            out["base"][name] = models[name]["k6"]["exact"]
            print(f"  base_{s:<6} k6 {models[name]['k6']['exact']:.3f}")

    # ---------- per-seed sanity ----------
    for s in seeds:
        name = f"p04_{s}"
        if name not in models:
            continue
        m = models[name]
        out["sanity"][name] = {
            "indist": m["indist"]["exact"],
            "retention": m["retention"]["exact"],
            "k6_wrong": m["k6_wrong"]["exact"],
            "k6_zeros": m["k6_zeros"]["exact"],
            "abs_wrong_minus_k6": round(abs(m["k6_wrong"]["exact"] - m["k6"]["exact"]), 4),
        }

    # ---------- summary ----------
    k0s, k1s, k6s = [], [], []
    k0_detail = {}
    for s in seeds:
        name = f"p04_{s}"
        if name not in models:
            continue
        m = models[name]
        k0s.append(m["k0"]["exact"])
        k1s.append(m["k1"]["exact"])
        k6s.append(m["k6"]["exact"])
        k0_detail[s] = {
            "exact": m["k0"]["exact"],
            "n": m["k0"].get("n"),
            "row_ci95": binom_ci(m["k0"]["exact"], m["k0"].get("n", 0)),
        }
    mean_k0, mean_k1, mean_k6 = mean(k0s), mean(k1s), mean(k6s)
    out["summary"] = {
        "k0_per_seed": k0s, "k0_mean": round(mean_k0, 4), "k0_seed_ci": seed_ci(k0s),
        "k0_detail": k0_detail,
        "k1_per_seed": k1s, "k1_mean": round(mean_k1, 4),
        "k6_per_seed": k6s, "k6_mean": round(mean_k6, 4), "k6_seed_ci": seed_ci(k6s),
        "demo_gain_k6_minus_k0_per_seed": [round(a - b, 4) for a, b in zip(k6s, k0s)],
        "demo_gain_k6_minus_k0_mean": round(mean_k6 - mean_k0, 4),
        "demo_gain_k1_minus_k0_per_seed": [round(a - b, 4) for a, b in zip(k1s, k0s)],
        "demo_gain_k1_minus_k0_mean": round(mean_k1 - mean_k0, 4),
    }

    # H6 reference curve on the same fresh rows (isolates the k=0 training intervention)
    h6_curve = {}
    for s in seeds:
        name = f"h6p04_{s}"
        if name in models:
            h6_curve[s] = [models[name][f"k{k}"]["exact"] for k in range(7)]
    if h6_curve:
        h6_k0 = [h6_curve[s][0] for s in h6_curve]
        out["h6_reference"] = {
            "curve_per_seed": h6_curve,
            "k0_per_seed": h6_k0, "k0_mean": round(mean(h6_k0), 4),
            "k1_per_seed": [h6_curve[s][1] for s in h6_curve],
            "k1_mean": round(mean([h6_curve[s][1] for s in h6_curve]), 4),
            "k6_per_seed": [h6_curve[s][6] for s in h6_curve],
            "k6_mean": round(mean([h6_curve[s][6] for s in h6_curve]), 4),
        }
        out["p04_minus_h6_per_k"] = [
            round(mean([models[f"p04_{s}"][f"k{k}"]["exact"] - h6_curve[s][k]
                        for s in h6_curve]), 4)
            for k in range(7)
        ]
        print("\n=== P0.4 - H6 on the same fresh rows (per k) ===")
        print("  k:      " + "".join(f"{k:>8}" for k in range(7)))
        print("  diff:   " + "".join(f"{v:>8.3f}" for v in out["p04_minus_h6_per_k"]))

    # ---------- gates (mean-level) ----------
    if mean_k0 >= 0.80:
        verdict = "binding_retired"
    elif mean_k0 <= 0.20 and mean_k1 >= 0.60:
        verdict = "binding_survives"
    else:
        verdict = "partial"
    out["verdict"] = verdict

    out["gates"]["S1_base_floor"] = all(v <= 0.20 for v in out["base"].values())
    out["gates"]["S2_learned"] = all(
        models[f"p04_{s}"]["indist"]["exact"] >= 0.80 for s in seeds if f"p04_{s}" in models)
    out["gates"]["S3_retention"] = all(
        models[f"p04_{s}"]["retention"]["exact"] >= 0.80 for s in seeds if f"p04_{s}" in models)
    out["gates"]["G_binding_retired"] = mean_k0 >= 0.80
    out["gates"]["G_binding_survives"] = mean_k0 <= 0.20 and mean_k1 >= 0.60
    out["gates"]["G_partial"] = 0.20 < mean_k0 < 0.80
    out["gates"]["G_no_dilution"] = mean_k6 >= 0.90

    # ---------- gates (per-seed replication) ----------
    ps = out["per_seed_gates"]
    ps["S1_base_floor"] = [out["base"].get(f"base_{s}", 1.0) <= 0.20 for s in seeds]
    ps["S2_learned"] = [models[f"p04_{s}"]["indist"]["exact"] >= 0.80 for s in seeds]
    ps["S3_retention"] = [models[f"p04_{s}"]["retention"]["exact"] >= 0.80 for s in seeds]
    ps["G_binding_retired"] = [v >= 0.80 for v in k0s]
    ps["G_binding_survives"] = [k0s[i] <= 0.20 and k1s[i] >= 0.60 for i in range(len(k0s))]
    ps["G_no_dilution"] = [v >= 0.90 for v in k6s]
    for k, v in ps.items():
        out["gates"][k + "_seeds"] = sum(v)
        out["gates"][k + "_n"] = len(v)

    # boundary flags: a seed sitting exactly on a threshold is reported, not silently passed
    out["boundary_flags"] = {
        "k1_at_or_below_0.60": {
            s: k1s[i] for i, s in enumerate(seeds) if k1s[i] <= 0.60 + 1e-9},
        "k0_at_or_above_0.20": {
            s: k0s[i] for i, s in enumerate(seeds) if k0s[i] >= 0.20 - 1e-9},
        "k6_at_or_below_0.90": {
            s: k6s[i] for i, s in enumerate(seeds) if k6s[i] <= 0.90 + 1e-9},
    }

    print("\n=== summary ===")
    print(json.dumps(out["summary"], indent=2))
    print("\n=== gates (mean level | seeds passing) ===")
    for k in ("S1_base_floor", "S2_learned", "S3_retention", "G_binding_retired",
              "G_binding_survives", "G_partial", "G_no_dilution"):
        v = out["gates"][k]
        n_ok = out["gates"].get(k + "_seeds")
        n_tot = out["gates"].get(k + "_n")
        extra = f" | {n_ok}/{n_tot} seeds" if n_ok is not None else ""
        print(f"  {k:<22} {'PASS' if v else 'FAIL'}{extra}")
    print(f"\nVERDICT: {verdict}")
    if any(out["boundary_flags"].values()):
        print("boundary flags:", json.dumps(out["boundary_flags"]))

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
