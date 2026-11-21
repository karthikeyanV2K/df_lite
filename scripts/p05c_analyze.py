"""
P0.5c analysis: headroom-controlled geometry re-run.

Reads runs/p05c_eval/*.json (6 checkpoints x 6 cells x 600 rows) and scores
P1-P5 and M1-M4 from P05C_PREREG.json. P4 compares against P0.5b's k1 value
for the same checkpoint, condition and policy (loaded from runs/p05b_analysis.json).

Usage:
  python scripts/p05c_analyze.py --eval_dir runs/p05c_eval --out runs/p05c_analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

TL = ["h5_s1337", "h5_s2024", "h6_s1337", "h6_s2024"]
S7 = ["h5_s7", "h6_s7"]
CELLS = {
    4: ["base", "ans_w6"],
    5: ["base", "ans_w5", "ans_w6", "lead_zero"],
}
ORDER = [f"k{k}:{c}" for k in (4, 5) for c in CELLS[k]]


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


def summarize(preds: list[str], answers: list[str], base_correct: list[int]) -> dict:
    """Per-cell summary used by the detail scripts (kept for parity with P0.5b)."""
    n = len(preds)
    correct = [int(p == a) for p, a in zip(preds, answers)]
    exact = sum(correct) / n
    cond = [correct[i] for i in range(n) if base_correct[i] == 1]
    retention = sum(cond) / len(cond) if cond else None
    lens = {}
    for p in preds:
        lens[str(len(p))] = lens.get(str(len(p)), 0) + 1
    return {
        "n": n,
        "exact": round(exact, 4),
        "ci": binom_ci(exact, n),
        "correct": correct,
        "pred": preds,
        "n_base_correct": len(cond),
        "retention_on_base_correct": round(retention, 4) if retention is not None else None,
        "conditional_penalty": round(1 - retention, 4) if retention is not None else None,
        "pred_len_hist": dict(sorted(lens.items(), key=lambda kv: int(kv[0]))),
        "frac_4char": round(sum(1 for p in preds if len(p) == 4) / n, 4),
        "frac_1char": round(sum(1 for p in preds if len(p) == 1) / n, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="runs/p05c_eval")
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--out", default="runs/p05c_analysis.json")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.eval_dir).glob("*.json")
                   if not p.name.startswith("_"))
    models: dict[str, dict] = {}
    family: dict[str, str] = {}
    query_preserved: dict[str, dict] = {}
    geometry: dict[str, dict] = {}
    headroom: dict[str, dict] = {}
    for p in files:
        blob = json.loads(p.read_text(encoding="utf-8"))
        fam = blob["family"]
        query_preserved[fam] = blob.get("query_preserved", {})
        geometry[fam] = blob.get("geometry", {})
        headroom[fam] = blob.get("headroom", {})
        for name, m in blob["models"].items():
            models[name] = m["results"]
            family[name] = fam
    names = sorted(models, key=lambda n: (family[n], n))
    print("models:", names)

    out: dict = {"experiment": "P0.5c", "models": {n: {"family": family[n]} for n in names},
                 "table": {}, "checks": {}, "predictions": {}, "curves": {},
                 "replication_vs_p05b": {}}

    # ---------------- per-cell table ----------------
    for name in names:
        row = {}
        print(f"\n=== {name} ({family[name]}) ===")
        for key in ORDER:
            k = int(key.split(":")[0][1:])
            base_key = f"k{k}:base"
            r = models[name][key]
            base_vec = models[name][base_key]["correct"]
            base_acc = sum(base_vec) / len(base_vec)
            acc = r["exact"]
            mc = mcnemar(r["correct"], base_vec) if key != base_key else None
            cond_ok = [r["correct"][i] for i in range(len(base_vec)) if base_vec[i] == 1]
            retention = round(sum(cond_ok) / len(cond_ok), 4) if cond_ok else None
            lens = {}
            for p in r["pred"]:
                lens[str(len(p))] = lens.get(str(len(p)), 0) + 1
            row[key] = {
                "n": r["n"], "exact": acc, "ci": binom_ci(acc, r["n"]),
                "base_exact": round(base_acc, 4), "delta": round(acc - base_acc, 4),
                "delta_ci": ([round(mc["diff"] - 1.96 * mc["se"], 4),
                              round(mc["diff"] + 1.96 * mc["se"], 4)] if mc else None),
                "mcnemar": mc,
                "n_base_correct": len(cond_ok),
                "retention_on_base_correct": retention,
                "conditional_penalty": (round(1 - retention, 4)
                                        if retention is not None else None),
                "pred_len_hist": dict(sorted(lens.items(), key=lambda kv: int(kv[0]))),
                "frac_4char": round(sum(1 for p in r["pred"] if len(p) == 4) / r["n"], 4),
                "frac_1char": round(sum(1 for p in r["pred"] if len(p) == 1) / r["n"], 4),
            }
            print(f"  {key:<14} {acc:.4f}  d {row[key]['delta']:+.4f}  "
                  f"cond_pen {row[key]['conditional_penalty']}  "
                  f"1char {row[key]['frac_1char']:.3f}  4char {row[key]['frac_4char']:.3f}")
        out["table"][name] = row

    # ---------------- controls ----------------
    m1 = {n: {key: out["table"][n][key]["base_exact"]
              for key in ORDER if key.endswith(":base")} for n in names}
    m1_min = min(v for d in m1.values() for v in d.values())
    out["checks"]["M1_ceiling"] = {"pass": all(v >= 0.50 for d in m1.values() for v in d.values()),
                                   "threshold": 0.50, "min_base": m1_min,
                                   "per_model_cell": m1}
    m2 = {}
    for fam, d in query_preserved.items():
        m2[fam] = {"all_preserved": all(v == args.limit for v in d.values()),
                   "n_cells": len(d), "min": min(d.values()) if d else None}
    out["checks"]["M2_query_preserved"] = {"pass": all(v["all_preserved"] for v in m2.values()),
                                           "per_family": m2}
    m3 = {}
    for fam, d in geometry.items():
        m3[fam] = {"all_pass": all(v["n_pass"] == v["n"] for v in d.values()),
                   "n_cells": len(d),
                   "min": min((v["n_pass"] for v in d.values()), default=None),
                   "fails": {k: v for k, v in d.items() if v["n_pass"] != v["n"]}}
    out["checks"]["M3_geometry_assertions"] = {"pass": all(v["all_pass"] for v in m3.values()),
                                               "per_family": m3}
    m4 = {}
    for fam, d in headroom.items():
        m4[fam] = {"all_pass": all(v["ok"] for v in d.values()),
                   "min_headroom": min((v["headroom"] for v in d.values()), default=None),
                   "per_cell": {k: v["headroom"] for k, v in d.items()}}
    out["checks"]["M4_headroom"] = {"pass": all(v["all_pass"] for v in m4.values()),
                                    "per_family": m4}

    t = out["table"]
    TLv = [n for n in TL if n in t]
    S7v = [n for n in S7 if n in t]

    # ---------------- predictions ----------------
    p1 = {n: {"frac_1char": t[n]["k5:lead_zero"]["frac_1char"],
              "exact": t[n]["k5:lead_zero"]["exact"],
              "pass": t[n]["k5:lead_zero"]["frac_1char"] < 0.10} for n in names}
    out["predictions"]["P1_lead_zero_not_capped"] = {
        "per_model": p1, "n_pass": sum(v["pass"] for v in p1.values()), "n": len(p1),
        "pass": sum(v["pass"] for v in p1.values()) >= 5,
        "rule": "k5:lead_zero 1-char fraction < 0.10 on >=5/6"}

    p2 = {n: {"frac_4char": t[n]["k5:ans_w6"]["frac_4char"],
              "exact": t[n]["k5:ans_w6"]["exact"],
              "pass": t[n]["k5:ans_w6"]["frac_4char"] >= 0.90} for n in names}
    out["predictions"]["P2_ans_w6_full_length"] = {
        "per_model": p2, "n_pass": sum(v["pass"] for v in p2.values()), "n": len(p2),
        "pass": sum(v["pass"] for v in p2.values()) >= 5,
        "rule": "k5:ans_w6 4-char fraction >= 0.90 on >=5/6"}

    p3 = {}
    for n in TLv:
        d6 = t[n]["k5:ans_w6"]["delta"]
        d5 = t[n]["k5:ans_w5"]["delta"]
        p3[n] = {"delta_w6": d6, "delta_w5": d5,
                 "gap_abs": round(abs(d6) - abs(d5), 4),
                 "pass": (abs(d6) - abs(d5)) >= 0}
    out["predictions"]["P3_width_order_k5"] = {
        "per_model": p3, "n_pass": sum(v["pass"] for v in p3.values()), "n": len(p3),
        "pass": sum(v["pass"] for v in p3.values()) >= 3,
        "rule": "|delta ans_w6| >= |delta ans_w5| at k=5 on >=3/4 template-locked"}

    p05b_path = Path("runs/p05b_analysis.json")
    p05b = json.loads(p05b_path.read_text(encoding="utf-8")) if p05b_path.exists() else None
    p4 = None
    if p05b is not None:
        k1 = p05b["table"]["h5_s1337"]["k1:ans_w5"]["conditional_penalty"]
        k5 = t["h5_s1337"]["k5:ans_w5"]["conditional_penalty"]
        k6 = p05b["table"]["h5_s1337"]["k6:ans_w5"]["conditional_penalty"]
        p4 = {"k1": k1, "k5": k5, "k6": k6,
              "growth_k5_minus_k1": round(k5 - k1, 4),
              "growth_k6_minus_k1": round(k6 - k1, 4),
              "pass_absolute": k5 <= 0.757,
              "pass_growth": (k5 - k1) <= 0.40,
              "pass": (k5 <= 0.757) and ((k5 - k1) <= 0.40)}
    out["predictions"]["P4_h5s1337_boundary"] = {
        "per_model": {"h5_s1337": p4},
        "pass": bool(p4 and p4["pass"]),
        "rule": "k5 cond penalty <= 0.757 and growth k5-k1 <= 0.40 (k6 was 0.957 / +0.60)"}

    p5 = {}
    for n in names:
        d = t[n]["k5:ans_w5"]["delta"]
        if n in S7v:
            p5[n] = {"delta": d, "pass": abs(d) <= 0.10}
        elif n in TLv:
            p5[n] = {"delta": d, "pass": abs(d) >= 0.20}
    s7_ok = all(v["pass"] for k, v in p5.items() if k in S7v)
    tl_ok = sum(1 for k, v in p5.items() if k in TLv and v["pass"]) >= 3
    out["predictions"]["P5_seed_split_k5"] = {
        "per_model": p5, "seed7_ok": s7_ok, "tl_ok": tl_ok,
        "pass": s7_ok and tl_ok,
        "rule": "seed 7 |delta ans_w5| <= 10 pp both AND >=3/4 TL |delta| >= 20 pp"}

    # ---------------- replication / curves ----------------
    if p05b is not None:
        for n in names:
            cmp = {}
            for cell in ("ans_w5", "ans_w6"):
                for k_new, k_old in ((5, 6), (5, 3), (4, 3)):
                    old_key = f"k{k_old}:{cell}"
                    new_key = f"k{k_new}:{cell}"
                    if old_key in p05b["table"][n] and new_key in t[n]:
                        cmp[f"{cell}_k{k_new}_vs_k{k_old}"] = {
                            "p05c_delta": t[n][new_key]["delta"],
                            "p05b_delta": p05b["table"][n][old_key]["delta"],
                            "difference": round(t[n][new_key]["delta"]
                                                - p05b["table"][n][old_key]["delta"], 4)}
            for cell in ("lead_zero",):
                if "k6:ans_w6" in p05b["table"][n]:
                    cmp["lead_zero_k5_vs_p05_invalid_k6"] = {
                        "p05c_frac_1char": t[n]["k5:lead_zero"]["frac_1char"],
                        "p05c_exact": t[n]["k5:lead_zero"]["exact"]}
            out["replication_vs_p05b"][n] = cmp

    out["curves"]["tl_mean"] = {
        "ans_w5": {f"k{k}": round(mean(t[n][f"k{k}:ans_w5"]["delta"] for n in TLv), 4)
                   for k in (5,)},
        "ans_w6": {f"k{k}": round(mean(t[n][f"k{k}:ans_w6"]["delta"] for n in TLv), 4)
                   for k in (4, 5)},
        "lead_zero": {f"k{k}": round(mean(t[n][f"k{k}:lead_zero"]["delta"] for n in TLv), 4)
                      for k in (5,)},
        "conditional_penalty_ans_w5": {
            f"k{k}": round(mean(t[n][f"k{k}:ans_w5"]["conditional_penalty"] for n in TLv), 4)
            for k in (5,)},
    }

    # ---------------- console summary ----------------
    print("\n=== controls ===")
    for k, v in out["checks"].items():
        extra = ""
        if k.startswith("M1"):
            extra = f"min {v['min_base']:.3f}"
        elif k.startswith("M4"):
            extra = f"min headroom {v['per_family']['h5']['min_headroom']}"
        print(f"  {k:<26} {'PASS' if v['pass'] else 'FAIL'}  {extra}")
    print("\n=== predictions ===")
    for key, short in [("P1_lead_zero_not_capped", "P1 lead_zero off cap"),
                       ("P2_ans_w6_full_length", "P2 ans_w6 full length"),
                       ("P3_width_order_k5", "P3 width order k5")]:
        o = out["predictions"][key]
        print(f"  {short:<26} {'PASS' if o['pass'] else 'FAIL'}  {o['n_pass']}/{o['n']}")
    o5 = out["predictions"]["P5_seed_split_k5"]
    print(f"  P5 seed split k5           {'PASS' if o5['pass'] else 'FAIL'}  "
          f"seed7_ok={o5['seed7_ok']} tl_ok={o5['tl_ok']}")
    o4 = out["predictions"]["P4_h5s1337_boundary"]
    print(f"  P4 h5s1337 boundary        {'PASS' if o4['pass'] else 'FAIL'}  "
          f"k5 {o4['per_model']['h5_s1337']['k5'] if o4['per_model']['h5_s1337'] else None}")

    print("\n=== k5 lead_zero length histogram (per model) ===")
    for n in names:
        print(f"  {n:<9} {t[n]['k5:lead_zero']['pred_len_hist']}  "
              f"exact {t[n]['k5:lead_zero']['exact']:.3f}")

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
