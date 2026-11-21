"""
P0.3 analysis: carry-2 cell table, registered gates, paired McNemar.

Reads the per-checkpoint JSONs written by eval/p03_eval.py and prints:

  model x seed x {all, c2=0, c2>=1} exact-match at k=6
  G1 state necessity : H6(c2>=1) - A(c2>=1) >= 0.15, and A(c2=0) >= 0.80
  G2 depth necessity : H6(c2=0) - B(c2=0) >= 0.15, and B(c2=0) >= 0.80
  G3 density effect  : B(c2>=1) - H5(c2>=1) >= 0.10
  G4 selection       : |k6_wrong - k6| <= 0.10
  G5 retention       : retention >= 0.80

Usage:
  python scripts/p03_analyze.py --eval_dir runs/p03_eval
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

T2 = 4.303  # t(0.975, df=2)


def load_models(eval_dir: Path) -> dict:
    models = {}
    for p in sorted(eval_dir.glob("*.json")):
        blob = json.loads(p.read_text(encoding="utf-8"))
        for name, m in blob.get("models", {}).items():
            models[name] = m["results"]
    return models


def cell(correct: list[int], n_carry2: list[int], want: str) -> list[int]:
    if want == "all":
        return correct
    if want == "c2=0":
        return [c for c, n in zip(correct, n_carry2) if n == 0]
    if want == "c2>=1":
        return [c for c, n in zip(correct, n_carry2) if n >= 1]
    raise ValueError(want)


def acc(xs: list[int]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def binom_ci(p: float, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    se = math.sqrt(max(p * (1 - p), 1e-12) / n)
    return (round(max(0.0, p - 1.96 * se), 4), round(min(1.0, p + 1.96 * se), 4))


def seed_ci(vals: list[float]) -> tuple[float, float]:
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    half = T2 * stdev(vals) / math.sqrt(len(vals))
    return (round(mean(vals) - half, 4), round(mean(vals) + half, 4))


def mcnemar(x: list[int], y: list[int]) -> dict:
    """Exact two-sided McNemar for paired binary vectors (x vs y)."""
    b = sum(1 for a, c in zip(x, y) if a == 1 and c == 0)
    c = sum(1 for a, c in zip(x, y) if a == 0 and c == 1)
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p": 1.0}
    # two-sided exact binomial, p=0.5
    probs = [math.comb(n, k) for k in range(n + 1)]
    total = 2 ** n
    tail = sum(p for p in probs if p <= probs[b]) / total
    # NOTE: do not round the p-value -- rounding to 6 decimals sends every
    # p < 5e-7 to 0.0 and destroys the record (fixed 2026-11-15 after the
    # first analysis pass wrote "p: 0.0" for the G1 cells).
    return {"b": b, "c": c, "p": min(1.0, tail)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="runs/p03_eval")
    ap.add_argument("--out", default="runs/p03_analysis.json")
    args = ap.parse_args()

    models = load_models(Path(args.eval_dir))
    families = ["h6", "a", "b", "h5"]
    seeds = sorted({name.split("_")[-1] for name in models if name.split("_")[0] in families})
    print("models:", sorted(models))
    print("seeds:", seeds)

    # Alignment check on the shared test rows.
    ref = None
    for name, res in models.items():
        nc = res["k6"]["n_carry2"]
        if ref is None:
            ref = nc
        elif nc != ref:
            raise SystemExit(f"row misalignment in {name}: n_carry2 vector differs")

    table = {}
    for fam in families:
        for s in seeds:
            name = f"{fam}_{s}"
            if name not in models:
                continue
            r = models[name]["k6"]
            row = {"all": round(acc(r["correct"]), 4)}
            for w in ("c2=0", "c2>=1"):
                xs = cell(r["correct"], r["n_carry2"], w)
                row[w] = round(acc(xs), 4)
                row[f"{w}_n"] = len(xs)
            table[name] = row

    print("\n=== k=6 cell table ===")
    print(f"{'model':<12} {'all':>6} {'c2=0':>6} {'c2>=1':>6}")
    for name, row in table.items():
        print(f"{name:<12} {row['all']:>6.3f} {row['c2=0']:>6.3f} {row['c2>=1']:>6.3f}")

    def vec(fam: str, s: str, cond: str = "k6") -> list[int]:
        return models[f"{fam}_{s}"][cond]["correct"]

    def nvec(fam: str, s: str) -> list[int]:
        return models[f"{fam}_{s}"]["k6"]["n_carry2"]

    def diffs(fam_x: str, fam_y: str, want: str) -> dict:
        per, det = [], {}
        for s in seeds:
            nx, ny = nvec(fam_x, s), nvec(fam_y, s)
            cx = cell(vec(fam_x, s), nx, want)
            cy = cell(vec(fam_y, s), ny, want)
            d = acc(cx) - acc(cy)
            per.append(round(d, 4))
            det[s] = {"x": round(acc(cx), 4), "y": round(acc(cy), 4),
                      "diff": round(d, 4), "n": len(cx), "mcnemar": mcnemar(cx, cy)}
        return {"per_seed_diff": per, "mean_diff": round(mean(per), 4),
                "seed_ci": seed_ci(per), "positive_seeds": sum(1 for x in per if x > 0),
                "detail": det}

    out: dict = {"table": table, "gates": {}, "comparisons": {}}

    print("\n=== registered comparisons ===")
    comps = {
        "G1_state_H6_minus_A_c2ge1": ("h6", "a", "c2>=1"),
        "G1_manip_H6_minus_A_c2eq0": ("h6", "a", "c2=0"),
        "G2_depth_H6_minus_B_c2eq0": ("h6", "b", "c2=0"),
        "G2_manip_H6_minus_B_c2ge1": ("h6", "b", "c2>=1"),
        "G3_density_B_minus_H5_c2ge1": ("b", "h5", "c2>=1"),
        "G3_collateral_B_minus_H5_c2eq0": ("b", "h5", "c2=0"),
        "marginal_A_minus_B": ("a", "b", "all"),
    }
    for label, (fx, fy, want) in comps.items():
        if not all(f"{f}_{s}" in models for f in (fx, fy) for s in seeds):
            print(f"{label:<36} SKIP (missing model)")
            continue
        d = diffs(fx, fy, want)
        out["comparisons"][label] = d
        print(f"{label:<36} mean {d['mean_diff']:+.3f}  CI {d['seed_ci']}  "
              f"seeds {d['per_seed_diff']}  +{d['positive_seeds']}/{len(seeds)}")
        for s in seeds:
            m = d["detail"][s]["mcnemar"]
            print(f"    {s:<6} {d['detail'][s]['x']:.3f} vs {d['detail'][s]['y']:.3f}  "
                  f"diff {d['detail'][s]['diff']:+.3f}  McNemar b={m['b']} c={m['c']} p={m['p']:.2e}")

    # A/B in-distribution and retention
    print("\n=== learned / retention / selection ===")
    for fam in ("a", "b"):
        for s in seeds:
            name = f"{fam}_{s}"
            if name not in models:
                continue
            m = models[name]
            ind = m["indist"]["exact"]
            ret = m["retention"]["exact"]
            k6 = m["k6"]["exact"]
            kw = m["k6_wrong"]["exact"]
            print(f"{name:<8} indist {ind:.3f}  retention {ret:.3f}  "
                  f"k6 {k6:.3f}  k6_wrong {kw:.3f}  |w-c| {abs(kw - k6):.3f}")
            out.setdefault("sanity", {})[name] = {
                "indist": ind, "retention": ret, "k6": k6, "k6_wrong": kw,
                "abs_wrong_minus_correct": round(abs(kw - k6), 4),
            }

    # Gate evaluation
    def gate(name: str, comp: str, threshold: float, extra_ok: bool = True) -> bool:
        if comp not in out["comparisons"]:
            out["gates"][name] = {"pass": False, "reason": "missing comparison"}
            return False
        d = out["comparisons"][comp]
        thr_ok = d["mean_diff"] >= threshold
        sign_ok = d["positive_seeds"] >= 2
        ok = thr_ok and sign_ok and extra_ok
        out["gates"][name] = {"pass": ok, "mean_diff": d["mean_diff"],
                              "threshold": threshold, "threshold_ok": thr_ok,
                              "positive_seeds": d["positive_seeds"], "sign_ok": sign_ok,
                              "guard_ok": extra_ok}
        return ok

    a0 = mean([table[f"a_{s}"]["c2=0"] for s in seeds if f"a_{s}" in table]) if any(
        f"a_{s}" in table for s in seeds) else float("nan")
    b0 = mean([table[f"b_{s}"]["c2=0"] for s in seeds if f"b_{s}" in table]) if any(
        f"b_{s}" in table for s in seeds) else float("nan")

    g1 = gate("G1_state", "G1_state_H6_minus_A_c2ge1", 0.15, extra_ok=(a0 >= 0.80))
    g2 = gate("G2_depth", "G2_depth_H6_minus_B_c2eq0", 0.15, extra_ok=(b0 >= 0.80))
    g3 = gate("G3_density", "G3_density_B_minus_H5_c2ge1", 0.10)

    # G4 / G5: hold on >=2/3 seeds for each new arm
    def arm_gate(check) -> dict:
        per = {}
        for fam in ("a", "b"):
            vals = [check(models[f"{fam}_{s}"]) for s in seeds if f"{fam}_{s}" in models]
            per[fam] = {"n": len(vals), "pass_count": sum(1 for v in vals if v),
                        "pass": len(vals) > 0 and sum(1 for v in vals if v) >= min(2, len(vals))}
        return {"pass": all(v["pass"] for v in per.values()), "arms": per}

    out["gates"]["G4_selection"] = arm_gate(
        lambda m: abs(m["k6_wrong"]["exact"] - m["k6"]["exact"]) <= 0.10
    )
    out["gates"]["G5_retention"] = arm_gate(lambda m: m["retention"]["exact"] >= 0.80)

    # S1 / S2: base floor and each arm learned its own distribution
    base_vals = [models[f"base_{s}"]["k6"]["exact"] for s in seeds if f"base_{s}" in models]
    out["gates"]["S1_base_floor"] = {
        "pass": bool(base_vals) and all(v <= 0.20 for v in base_vals),
        "values": base_vals,
    }
    learned = {}
    for fam in ("a", "b"):
        vals = [models[f"{fam}_{s}"]["indist"]["exact"] for s in seeds if f"{fam}_{s}" in models]
        learned[fam] = {
            "values": vals,
            "pass_count": sum(1 for v in vals if v >= 0.80),
            "pass": len(vals) > 0 and sum(1 for v in vals if v >= 0.80) >= min(2, len(vals)),
        }
    out["gates"]["S2_learned"] = {
        "pass": all(v["pass"] for v in learned.values()),
        "arms": learned,
    }

    print("\n=== registered gates ===")
    for name, g in out["gates"].items():
        detail = ""
        if "threshold_ok" in g:
            detail = (f"threshold {g['mean_diff']:+.3f} {'ok' if g['threshold_ok'] else 'MISS'} | "
                      f"sign {g['positive_seeds']}/{len(seeds)} {'ok' if g['sign_ok'] else 'MISS'} | "
                      f"guard {'ok' if g['guard_ok'] else 'MISS'}")
        print(f"{name:<18} {'PASS' if g['pass'] else 'FAIL'}  {detail}")

    g2_diff = out["comparisons"].get("G2_depth_H6_minus_B_c2eq0", {}).get("mean_diff")
    g2g = out["gates"]["G2_depth"]
    # The registered decision tree assumes G2 can only fail on its threshold.
    # It can also fail on its competence guard (B's all-1 accuracy), which is a
    # different failure mode: the depth comparison itself may still hold.
    g2_threshold = bool(g2g.get("threshold_ok")) and bool(g2g.get("sign_ok"))
    g2_guard = bool(g2g.get("guard_ok"))
    if not out["gates"]["S1_base_floor"]["pass"] or not out["gates"]["S2_learned"]["pass"]:
        verdict = "manipulation_failed"
    elif g1 and g2:
        verdict = "joint_necessity"
    elif g1 and g2_threshold and not g2_guard:
        verdict = "joint_necessity_guard_failed"
    elif g1:
        verdict = "state_primary"
    elif g2:
        verdict = "depth_primary"
    elif g2_diff is not None and g2_diff < 0:
        verdict = "substitution"
    else:
        verdict = "inconclusive"
    out["verdict"] = verdict
    out["verdict_registered_tree"] = {
        "note": "P03_PREREG's decision tree has no label for 'G2 threshold passed, guard failed'; "
                "the registered verdict is reported verbatim and the edge case is flagged.",
        "G1_pass": g1, "G2_pass": g2, "G2_threshold_and_sign_ok": g2_threshold,
        "G2_guard_ok": g2_guard,
        "registered_label": ("joint_necessity" if (g1 and g2) else
                             "state_primary" if g1 else
                             "depth_primary" if g2 else
                             "substitution" if (g2_diff is not None and g2_diff < 0) else
                             "inconclusive"),
    }
    print(f"\nVERDICT: {verdict}")
    print(f"registered-tree label: {out['verdict_registered_tree']['registered_label']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
