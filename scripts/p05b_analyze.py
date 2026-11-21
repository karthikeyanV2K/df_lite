"""
P0.5b analysis: geometry dissociation ladder.

Reads runs/p05b_eval/*.json (6 checkpoints x 14 cells x 600 rows) and scores
the registered hypotheses P1-P6 and controls M1-M3 from P05B_PREREG.json,
including amendments A1-A3 (count rules; ceiling-free conditional penalty as
P2's primary statistic; generation-count correction).

Usage:
  python scripts/p05b_analyze.py --eval_dir runs/p05b_eval --out runs/p05b_analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

KS = [1, 2, 3, 6]
ALL_K = ["base", "ans_w5", "ans_w6"]
K6_ONLY = ["ans_w3", "arity2_w5"]
TL = ["h5_s1337", "h5_s2024", "h6_s1337", "h6_s2024"]  # template-locked (P0.5)
S7 = ["h5_s7", "h6_s7"]                                 # format-robust (P0.5)


def cell_order() -> list[str]:
    out = []
    for k in KS:
        out += [f"k{k}:{c}" for c in ALL_K + (K6_ONLY if k == 6 else [])]
    return out


def binom_ci(p: float, n: int) -> list[float]:
    se = math.sqrt(max(p * (1 - p), 1e-12) / max(n, 1))
    return [round(max(0.0, p - 1.96 * se), 4), round(min(1.0, p + 1.96 * se), 4)]


def mcnemar(x: list[int], y: list[int]) -> dict:
    b = sum(1 for a, c in zip(x, y) if a == 1 and c == 0)
    c = sum(1 for a, c in zip(x, y) if a == 0 and c == 1)
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p": 1.0, "diff": 0.0, "se": 0.0}
    probs = [math.comb(n, k) for k in range(n + 1)]
    tail = sum(p for p in probs if p <= probs[b]) / (2 ** n)
    return {"b": b, "c": c, "p": min(1.0, tail), "diff": round((b - c) / len(x), 4),
            "se": round(math.sqrt(n) / len(x), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="runs/p05b_eval")
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--out", default="runs/p05b_analysis.json")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.eval_dir).glob("*.json")
                   if not p.name.startswith("_"))
    models: dict[str, dict] = {}
    family: dict[str, str] = {}
    query_preserved: dict[str, dict] = {}
    geometry: dict[str, dict] = {}
    for p in files:
        blob = json.loads(p.read_text(encoding="utf-8"))
        fam = blob["family"]
        query_preserved[fam] = blob.get("query_preserved", {})
        geometry[fam] = blob.get("geometry", {})
        for name, m in blob["models"].items():
            models[name] = m["results"]
            family[name] = fam
    names = sorted(models, key=lambda n: (family[n], n))
    print("models:", names)

    order = cell_order()
    tl = [n for n in TL if n in models]
    s7 = [n for n in S7 if n in models]

    out: dict = {"experiment": "P0.5b", "amendments_applied": ["A1", "A2", "A3"],
                 "models": {}, "family": {}, "table": {}, "checks": {},
                 "predictions": {}, "curves": {}, "headline": {}}
    out["models"] = {n: {"family": family[n]} for n in names}

    # ---------------- per-model table ----------------
    for name in names:
        row = {}
        print(f"\n=== {name} ({family[name]}) ===")
        for key in order:
            r = models[name][key]
            k = key.split(":")[0]
            base_key = f"{k}:base"
            base_acc = models[name][base_key]["exact"]
            base_vec = models[name][base_key]["correct"]
            acc = r["exact"]
            delta = round(acc - base_acc, 4)
            mc = mcnemar(r["correct"], base_vec) if key != base_key else None
            cond_ok = [r["correct"][i] for i in range(len(base_vec)) if base_vec[i] == 1]
            retention = round(sum(cond_ok) / len(cond_ok), 4) if cond_ok else None
            row[key] = {
                "n": r["n"], "exact": acc, "ci": binom_ci(acc, r["n"]),
                "base_exact": base_acc, "delta": delta,
                "delta_ci": ([round(mc["diff"] - 1.96 * mc["se"], 4),
                              round(mc["diff"] + 1.96 * mc["se"], 4)] if mc else None),
                "mcnemar": mc,
                "n_base_correct": len(cond_ok),
                "retention_on_base_correct": retention,
                "conditional_penalty": (round(1 - retention, 4)
                                        if retention is not None else None),
                "conditional_penalty_ci": (binom_ci(retention, len(cond_ok))
                                           if retention is not None else None),
                "pred_len_hist": {str(L): sum(1 for p in r["pred"] if len(p) == L)
                                  for L in sorted({len(p) for p in r["pred"]})},
                "frac_4digit": round(sum(1 for p in r["pred"]
                                         if len(p) == 4 and all(ch in "0123456789" for ch in p))
                                     / len(r["pred"]), 4),
            }
            print(f"  {key:<18} {acc:.4f}  d {delta:+.4f}  "
                  f"cond_pen {row[key]['conditional_penalty']:+.4f}  "
                  f"ret {retention}" + (f"  b={mc['b']} c={mc['c']} p={mc['p']:.3g}"
                                        if mc else ""))
        out["table"][name] = row

    # ---------------- controls ----------------
    m1 = {n: {key: out["table"][n][key]["base_exact"] for key in order if key.endswith(":base")}
          for n in names}
    m1_min = min(v for d in m1.values() for v in d.values())
    m1_ok = all(v >= 0.50 for d in m1.values() for v in d.values())
    m2 = {}
    for fam, d in query_preserved.items():
        m2[fam] = {"all_preserved": all(v == args.limit for v in d.values()),
                   "n_cells": len(d), "min": min(d.values()) if d else None}
    m3 = {}
    for fam, d in geometry.items():
        m3[fam] = {"all_pass": all(v["n_pass"] == v["n"] for v in d.values()),
                   "n_cells": len(d),
                   "min": min((v["n_pass"] for v in d.values()), default=None),
                   "fails": {k: v for k, v in d.items() if v["n_pass"] != v["n"]}}
    out["checks"]["M1_ceiling"] = {"pass": m1_ok, "threshold": 0.50,
                                   "min_base": m1_min, "per_model_cell": m1}
    out["checks"]["M2_query_preserved"] = {"pass": all(v["all_preserved"] for v in m2.values()),
                                           "per_family": m2}
    out["checks"]["M3_geometry_assertions"] = {"pass": all(v["all_pass"] for v in m3.values()),
                                               "per_family": m3}

    # ---------------- helper ----------------
    TLv = tl
    S7v = s7
    t = out["table"]

    def p1_cell(n: str) -> dict:
        d6 = t[n]["k6:ans_w6"]["delta"]
        d5 = t[n]["k6:ans_w5"]["delta"]
        return {"delta_w6": d6, "delta_w5": d5,
                "gap_abs": round(abs(d6) - abs(d5), 4),
                "pass": (abs(d6) - abs(d5)) >= 0.05}

    def p2_cell(n: str, stat: str = "cond") -> dict:
        if stat == "cond":
            a = t[n]["k6:ans_w5"]["conditional_penalty"]
            b = t[n]["k1:ans_w5"]["conditional_penalty"]
        else:
            a = abs(t[n]["k6:ans_w5"]["delta"])
            b = abs(t[n]["k1:ans_w5"]["delta"])
        return {"k6": a, "k1": b, "growth": round(a - b, 4),
                "pass_grow": (a - b) >= 0.05, "pass_flat": abs(a - b) < 0.05}

    def p4_cell(n: str) -> dict:
        d = t[n]["k6:arity2_w5"]["delta"]
        return {"delta": d, "pass": abs(d) <= 0.20}

    # ---------------- predictions ----------------
    p1 = {n: p1_cell(n) for n in TLv}
    out["predictions"]["P1_length_dose_response"] = {
        "per_model": p1, "n_pass": sum(v["pass"] for v in p1.values()),
        "n": len(p1), "pass": sum(v["pass"] for v in p1.values()) >= 3,
        "rule": "at k=6, |delta(ans_w6)| - |delta(ans_w5)| >= 5 pp on >=3/4"}

    p2_cond = {n: p2_cell(n, "cond") for n in TLv}
    p2_abs = {n: p2_cell(n, "abs") for n in TLv}
    p2p = sum(v["pass_grow"] for v in p2_cond.values())
    p2a = sum(v["pass_grow"] for v in p2_abs.values())
    out["predictions"]["P2_absolute_position"] = {
        "per_model_conditional_primary": p2_cond,
        "per_model_absolute_secondary": p2_abs,
        "n_pass_conditional": p2p, "n_pass_absolute": p2a, "n": len(TLv),
        "pass": p2p >= 3,
        "pass_absolute": p2a >= 3,
        "statistics_disagree": (p2p >= 3) != (p2a >= 3),
        "rule": "conditional penalty, k6 - k1, >= 5 pp on >=3/4 (A2); absolute delta reported alongside"}

    p3_cond = {n: {"growth": p2_cond[n]["growth"],
                   "pass_flat": p2_cond[n]["pass_flat"]} for n in TLv}
    p3_abs = {n: {"growth": p2_abs[n]["growth"],
                  "pass_flat": p2_abs[n]["pass_flat"]} for n in TLv}
    p3p = sum(v["pass_flat"] for v in p3_cond.values())
    p3a = sum(v["pass_flat"] for v in p3_abs.values())
    out["predictions"]["P3_per_line_local_rule"] = {
        "per_model_conditional": p3_cond, "per_model_absolute": p3_abs,
        "n_pass_conditional": p3p, "n_pass_absolute": p3a, "n": len(TLv),
        "pass": p3p >= 3, "pass_absolute": p3a >= 3,
        "note": "registered alternative to P2; both are reported so the curve, not the label, decides"}

    p4 = {n: p4_cell(n) for n in names}
    out["predictions"]["P4_arity_positive_control"] = {
        "per_model": p4, "n_pass": sum(v["pass"] for v in p4.values()), "n": len(p4),
        "pass": sum(v["pass"] for v in p4.values()) >= 5,
        "rule": "at k=6, |delta(arity2_w5)| <= 20 pp on >=5/6"}

    p5 = {n: {"delta_w5_k6": t[n]["k6:ans_w5"]["delta"],
              "pass": t[n]["k6:ans_w5"]["delta"] >= -0.10} for n in S7v}
    out["predictions"]["P5_s7_flat"] = {
        "per_model": p5, "n_pass": sum(v["pass"] for v in p5.values()), "n": len(p5),
        "pass": all(v["pass"] for v in p5.values()),
        "rule": "on both seed-7 checkpoints, ans_w5 penalty at k=6 <= 10 pp"}

    p6 = {n: {"abs_w3": abs(t[n]["k6:ans_w3"]["delta"]),
              "abs_w5": abs(t[n]["k6:ans_w5"]["delta"]),
              "pass": abs(t[n]["k6:ans_w3"]["delta"]) >= abs(t[n]["k6:ans_w5"]["delta"])}
          for n in TLv}
    out["predictions"]["P6_truncation_worse_than_padding"] = {
        "per_model": p6, "n_pass": sum(v["pass"] for v in p6.values()), "n": len(p6),
        "descriptive": True,
        "note": "at k=6, |delta(ans_w3)| >= |delta(ans_w5)| on the template-locked checkpoints"}

    # ---------------- curves ----------------
    for name in names:
        out["curves"][name] = {
            "ans_w5": {f"k{k}": {"delta": t[name][f"k{k}:ans_w5"]["delta"],
                                 "conditional_penalty": t[name][f"k{k}:ans_w5"]["conditional_penalty"]}
                       for k in KS},
            "ans_w6": {f"k{k}": {"delta": t[name][f"k{k}:ans_w6"]["delta"],
                                 "conditional_penalty": t[name][f"k{k}:ans_w6"]["conditional_penalty"]}
                       for k in KS},
        }
    out["curves"]["tl_mean"] = {
        "ans_w5": {f"k{k}": {"delta": round(mean(t[n][f"k{k}:ans_w5"]["delta"] for n in TLv), 4),
                             "conditional_penalty": round(mean(
                                 t[n][f"k{k}:ans_w5"]["conditional_penalty"] for n in TLv), 4)}
                   for k in KS},
        "ans_w6": {f"k{k}": {"delta": round(mean(t[n][f"k{k}:ans_w6"]["delta"] for n in TLv), 4),
                             "conditional_penalty": round(mean(
                                 t[n][f"k{k}:ans_w6"]["conditional_penalty"] for n in TLv), 4)}
                   for k in KS},
    }

    # ---------------- replication against P0.5 ----------------
    p05_path = Path("runs/p05_analysis.json")
    if p05_path.exists():
        p05 = json.loads(p05_path.read_text(encoding="utf-8"))
        rep = {}
        for n in names:
            if n in p05.get("table", {}) and "sch_ans_w5" in p05["table"][n]:
                old = p05["table"][n]["sch_ans_w5"]["delta"]
                new = t[n]["k6:ans_w5"]["delta"]
                rep[n] = {"p05_sch_ans_w5_delta": old, "p05b_k6_ans_w5_delta": new,
                          "difference": round(new - old, 4)}
        out["replication_vs_p05"] = rep

    # ---------------- headline ----------------
    out["headline"] = {
        "tl_mean_abs_delta_ans_w5": {f"k{k}": round(mean(
            abs(t[n][f"k{k}:ans_w5"]["delta"]) for n in TLv), 4) for k in KS},
        "tl_mean_cond_pen_ans_w5": {f"k{k}": round(mean(
            t[n][f"k{k}:ans_w5"]["conditional_penalty"] for n in TLv), 4) for k in KS},
        "tl_mean_abs_delta_ans_w6": {f"k{k}": round(mean(
            abs(t[n][f"k{k}:ans_w6"]["delta"]) for n in TLv), 4) for k in KS},
        "s7_abs_delta_ans_w5": {n: {f"k{k}": t[n][f"k{k}:ans_w5"]["delta"] for k in KS}
                                for n in S7v},
    }

    # ---------------- console summary ----------------
    print("\n=== controls ===")
    for k, v in out["checks"].items():
        print(f"  {k:<26} {'PASS' if v['pass'] else 'FAIL'}  "
              + (f"min {v['min_base']:.3f}" if k.startswith("M1") else ""))
    print("\n=== predictions ===")
    print(f"  P1 length dose          {'PASS' if out['predictions']['P1_length_dose_response']['pass'] else 'FAIL'}  "
          f"{out['predictions']['P1_length_dose_response']['n_pass']}/4")
    p2o = out["predictions"]["P2_absolute_position"]
    print(f"  P2 absolute position    {'PASS' if p2o['pass'] else 'FAIL'}  "
          f"cond {p2o['n_pass_conditional']}/4  abs {p2o['n_pass_absolute']}/4"
          + ("  STATISTICS DISAGREE" if p2o["statistics_disagree"] else ""))
    p3o = out["predictions"]["P3_per_line_local_rule"]
    print(f"  P3 per-line local       {'PASS' if p3o['pass'] else 'FAIL'}  "
          f"cond {p3o['n_pass_conditional']}/4  abs {p3o['n_pass_absolute']}/4")
    p4o = out["predictions"]["P4_arity_positive_control"]
    print(f"  P4 arity control        {'PASS' if p4o['pass'] else 'FAIL'}  {p4o['n_pass']}/6")
    p5o = out["predictions"]["P5_s7_flat"]
    print(f"  P5 seed-7 flat          {'PASS' if p5o['pass'] else 'FAIL'}  {p5o['n_pass']}/2")
    p6o = out["predictions"]["P6_truncation_worse_than_padding"]
    print(f"  P6 truncation (descr)   {p6o['n_pass']}/4")

    print("\n=== TL mean curves (absolute delta / conditional penalty) ===")
    for cond in ("ans_w5", "ans_w6"):
        line = f"  {cond:<8}"
        for k in KS:
            c = out["curves"]["tl_mean"][cond][f"k{k}"]
            line += f"  k{k} {c['delta']:+.3f}/{c['conditional_penalty']:+.3f}"
        print(line)
    print("\n=== seed 7 (absolute delta, ans_w5) ===")
    for n in S7v:
        print(f"  {n:<8} " + "  ".join(
            f"k{k} {t[n][f'k{k}:ans_w5']['delta']:+.4f}" for k in KS))

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
