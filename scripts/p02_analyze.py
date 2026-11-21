"""
P0.2 analysis: budget-matched d2 + fresh common-row ladder re-score.

Reads runs/p02_eval/*.json (produced by eval/p03_eval.py on data/p02_common)
and reports:

  1. The common-row ladder table: k0..k6 + indist for every checkpoint family
     (h4_3k, h4_5k, h5, h6, base) x seed.
  2. Registered gates (P02_PREREG.json):
       S1_base_floor      base k6 <= 0.20 on >= 2/3 seeds
       G_floor_survives   h4_5k k6 mean <= 0.20 AND <= 0.20 on >= 2/3 seeds
       G_budget_confound  h4_5k k6 mean > 0.50
       G_inconclusive_band 0.20 < mean <= 0.50
       G_ordering         k6(h4_5k) < k6(h5) < k6(h6) per seed AND adjacent-pair
                          exact McNemar p < 0.01 on >= 2/3 seeds per pair
       G_budget_effect    DESCRIPTIVE: paired h4_3k vs h4_5k per seed, all k
  3. The registered three-way verdict: floor_survives / budget_confound /
     inconclusive, plus the ordering verdict.

Usage:
  python scripts/p02_analyze.py --eval_dir runs/p02_eval --out runs/p02_analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

T2 = 4.303
FAMILIES = [("h4_3k", "h4"), ("h4_5k", "p02_h45k"), ("h5", "h5"), ("h6", "h6"), ("base", "base")]


def load_models(eval_dir: Path) -> dict:
    models = {}
    for p in sorted(eval_dir.glob("*.json")):
        blob = json.loads(p.read_text(encoding="utf-8"))
        for name, m in blob.get("models", {}).items():
            models[name] = m["results"]
    return models


def binom_ci(p: float, n: int) -> list:
    if not n:
        return [None, None]
    se = math.sqrt(max(p * (1 - p), 1e-12) / n)
    return [round(max(0.0, p - 1.96 * se), 4), round(min(1.0, p + 1.96 * se), 4)]


def seed_ci(vals: list) -> list:
    if len(vals) < 2:
        return [None, None]
    half = T2 * stdev(vals) / math.sqrt(len(vals))
    return [round(mean(vals) - half, 4), round(mean(vals) + half, 4)]


def mcnemar(x: list, y: list) -> dict:
    """Exact two-sided McNemar on paired binary vectors (x = first arg)."""
    b = sum(1 for a, c in zip(x, y) if a == 1 and c == 0)
    c = sum(1 for a, c in zip(x, y) if a == 0 and c == 1)
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    probs = [math.comb(n, k) for k in range(n + 1)]
    tail = sum(p for p in probs if p <= probs[b]) / (2 ** n)
    return {"b": b, "c": c, "p": min(1.0, tail)}  # never round the p-value


def paired(a: list, b: list) -> dict:
    m = mcnemar(a, b)
    m["n"] = len(a)
    m["exact_a"] = round(sum(a) / len(a), 4)
    m["exact_b"] = round(sum(b) / len(b), 4)
    m["diff"] = round(m["exact_a"] - m["exact_b"], 4)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="runs/p02_eval")
    ap.add_argument("--out", default="runs/p02_analysis.json")
    args = ap.parse_args()

    models = load_models(Path(args.eval_dir))
    seeds = sorted({n.split("_")[-1] for n in models})
    print("models:", sorted(models))
    print("seeds:", seeds)
    if not seeds:
        raise SystemExit("no eval JSONs found")

    out: dict = {"table": {}, "gates": {}, "comparisons": {}}

    # ---------- ladder table ----------
    print("\n=== common-row ladder (exact match, first 500 rows per k) ===")
    hdr = f"{'family':<7}{'seed':<7}" + "".join(f"{'k' + str(k):>8}" for k in range(7)) + f"{'indist':>8}"
    print(hdr)
    for fam, prefix in FAMILIES:
        for s in seeds:
            name = f"{prefix}_{s}"
            if name not in models:
                continue
            m = models[name]
            curve = [m[f"k{k}"]["exact"] for k in range(7)]
            ind = m["indist"]["exact"] if "indist" in m else None
            out["table"][name] = {"curve": curve, "indist": ind,
                                  "k6_ci": binom_ci(curve[6], m["k6"].get("n", 0))}
            ind_s = f"{ind:>8.3f}" if isinstance(ind, (int, float)) else f"{'-':>8}"
            print(f"{fam:<7}{s:<7}" + "".join(f"{v:>8.3f}" for v in curve) + ind_s)

    def k6(fam: str, s: str) -> float:
        prefix = dict(FAMILIES)[fam]
        return models[f"{prefix}_{s}"]["k6"]["exact"]

    def vec(fam: str, s: str, k: str = "k6") -> list:
        prefix = dict(FAMILIES)[fam]
        return models[f"{prefix}_{s}"][k]["correct"]

    # ---------- S1 base floor ----------
    base_k6 = [k6("base", s) for s in seeds if f"base_{s}" in models]
    out["gates"]["S1_base_floor"] = {
        "pass": sum(v <= 0.20 for v in base_k6) >= 2 and len(base_k6) >= 2,
        "values": base_k6,
        "seeds_ok": sum(v <= 0.20 for v in base_k6),
    }

    # ---------- the three-way budget classification ----------
    k5 = [k6("h4_5k", s) for s in seeds if f"p02_h45k_{s}" in models]
    mean_k5 = mean(k5) if k5 else None
    out["gates"]["G_floor_survives"] = {
        "pass": mean_k5 is not None and mean_k5 <= 0.20 and sum(v <= 0.20 for v in k5) >= 2,
        "values": k5, "mean": round(mean_k5, 4) if k5 else None,
        "seed_ci": seed_ci(k5) if k5 else None,
    }
    out["gates"]["G_budget_confound"] = {
        "pass": mean_k5 is not None and mean_k5 > 0.50,
        "values": k5, "mean": round(mean_k5, 4) if k5 else None,
    }
    out["gates"]["G_inconclusive_band"] = {
        "pass": mean_k5 is not None and 0.20 < mean_k5 <= 0.50,
    }
    if out["gates"]["G_floor_survives"]["pass"]:
        verdict = "floor_survives"
    elif out["gates"]["G_budget_confound"]["pass"]:
        verdict = "budget_confound"
    else:
        verdict = "inconclusive"
    out["verdict"] = verdict

    # ---------- G_ordering ----------
    # Each pair is (higher rung, lower rung); the higher rung should WIN, i.e.
    # paired diff = vec(higher) - vec(lower) > 0.
    ord_pairs = {"d1_gt_d2": ("h5", "h4_5k"), "d0_gt_d1": ("h6", "h5")}
    ordering = {}
    for label, (hi_fam, lo_fam) in ord_pairs.items():
        per_seed = {}
        sign_ok = 0
        p_ok = 0
        for s in seeds:
            if f"{dict(FAMILIES)[hi_fam]}_{s}" not in models or f"{dict(FAMILIES)[lo_fam]}_{s}" not in models:
                continue
            r = paired(vec(hi_fam, s), vec(lo_fam, s))  # hi should WIN (higher acc)
            per_seed[s] = r
            sign_ok += int(r["diff"] > 0)
            p_ok += int(r["p"] < 0.01)
        ordering[label] = {
            "pair": f"{hi_fam} > {lo_fam} (accuracy)",
            "per_seed": per_seed,
            "sign_seeds": sign_ok,
            "p_seeds": p_ok,
            "n_seeds": len(per_seed),
        }
    out["comparisons"]["G_ordering"] = ordering
    out["gates"]["G_ordering"] = {
        "pass": bool(ordering) and all(
            o["sign_seeds"] >= 2 and o["p_seeds"] >= 2 for o in ordering.values()
        ) and len(ordering) == len(ord_pairs),
        "detail": {k: {"sign": f"{v['sign_seeds']}/{v['n_seeds']}",
                       "p<0.01": f"{v['p_seeds']}/{v['n_seeds']}"}
                   for k, v in ordering.items()},
    }

    # ---------- G_budget_effect (descriptive): h4_3k vs h4_5k, all k ----------
    eff = {}
    for k in range(7):
        key = f"k{k}"
        per_seed = {}
        for s in seeds:
            if f"h4_{s}" in models and f"p02_h45k_{s}" in models:
                per_seed[s] = paired(vec("h4_5k", s, key), vec("h4_3k", s, key))
        if per_seed:
            eff[key] = {
                "per_seed": per_seed,
                "mean_diff": round(mean(r["diff"] for r in per_seed.values()), 4),
                "seed_ci": seed_ci([r["diff"] for r in per_seed.values()]),
            }
    out["comparisons"]["G_budget_effect_h4_5k_minus_h4_3k"] = eff
    out["gates"]["G_budget_effect"] = {
        "pass": None,
        "note": "descriptive only (registered); k6 is the endpoint of interest",
        "k6_mean_diff": eff.get("k6", {}).get("mean_diff") if eff else None,
    }

    # ---------- console ----------
    print("\n=== registered gates ===")
    for name, g in out["gates"].items():
        if name == "G_budget_effect":
            print(f"  {name:<20} descriptive  k6 diff {g['k6_mean_diff']}")
            continue
        status = "PASS" if g["pass"] else "FAIL"
        extra = ""
        if "values" in g and g["values"] is not None:
            extra = f"  values {g['values']}"
        if "detail" in g:
            extra += f"  {g['detail']}"
        print(f"  {name:<20} {status}{extra}")
    print(f"\nVERDICT (three-way, registered): {verdict}")
    o = out["gates"]["G_ordering"]
    print(f"ordering (d2 < d1 < d0 at k6): {'PASS' if o['pass'] else 'FAIL'}  {o['detail']}")

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
