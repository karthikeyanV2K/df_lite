"""
P0.5 analysis: demo schema + answer-perturbation battery.

Reads runs/p05_eval/*.json (6 checkpoints x 17 conditions x 600 rows) and
scores the registered predictions P1-P8 and controls M1-M3 from
P05_PREREG.json. No gate: this is a descriptive battery with registered
predictions, and every condition x checkpoint cell is reported.

Usage:
  python scripts/p05_analyze.py --eval_dir runs/p05_eval --out runs/p05_analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

SMALL = ["ans_p1", "ans_m1", "ans_p7", "ans_m7"]
SCHEMA = ["sch_ans_w3", "sch_ans_w5", "sch_no_equals", "sch_arity2",
          "sch_arity2_w5", "base9_demos"]
ORDER = [
    "demo_correct",
    "ans_p1", "ans_m1", "ans_p7", "ans_m7", "ans_p50",
    "ans_random", "ans_shuffled", "ans_zeros",
    "sch_ans_w3", "sch_ans_w5", "sch_no_equals", "sch_arity2",
    "sch_arity2_w5", "sch_scramble_lhs", "sch_lead_zero",
    "base9_demos",
]


def binom_ci(p: float, n: int) -> list[float]:
    se = math.sqrt(max(p * (1 - p), 1e-12) / n)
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
    ap.add_argument("--eval_dir", default="runs/p05_eval")
    ap.add_argument("--data", default="data/p05_schema")
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--out", default="runs/p05_analysis.json")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.eval_dir).glob("*.json") if not p.name.startswith("_"))
    models: dict[str, dict] = {}
    family: dict[str, str] = {}
    query_preserved: dict[str, dict] = {}
    for p in files:
        blob = json.loads(p.read_text(encoding="utf-8"))
        fam = blob["family"]
        query_preserved[fam] = blob.get("query_preserved", {})
        for name, m in blob["models"].items():
            models[name] = {c: m["results"][c] for c in m["results"]}
            family[name] = fam
    names = sorted(models, key=lambda n: (family[n], n))
    print("models:", names)

    # ---- query digit-9 split for P8 (rows are in file order, same limit) ----
    nine: dict[str, list[int]] = {}
    for fam in sorted(set(family.values())):
        rows = [json.loads(l) for l in
                (Path(args.data) / f"test_{fam}" / "test.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
        nine[fam] = [int("9" in r["prompt"].splitlines()[-1]) for r in rows]

    out: dict = {"experiment": "P0.5", "models": {}, "table": {}, "mcnemar": {},
                 "conditional_retention": {}, "checks": {}, "predictions": {}}

    # ---------------- per-model table ----------------
    for name in names:
        base = models[name]["demo_correct"]["correct"]
        base_acc = models[name]["demo_correct"]["exact"]
        row = {}
        print(f"\n=== {name} ({family[name]})  baseline {base_acc:.4f} ===")
        for cond in ORDER:
            r = models[name][cond]
            acc = r["exact"]
            delta = round(acc - base_acc, 4)
            mc = mcnemar(r["correct"], base) if cond != "demo_correct" else None
            cond_ok = [r["correct"][i] for i in range(len(base)) if base[i] == 1]
            row[cond] = {
                "n": r["n"], "exact": acc, "ci": binom_ci(acc, r["n"]),
                "delta": delta,
                "delta_ci": ([round(mc["diff"] - 1.96 * mc["se"], 4),
                              round(mc["diff"] + 1.96 * mc["se"], 4)] if mc else None),
                "mcnemar": mc,
                "retention_on_base_correct": round(sum(cond_ok) / len(cond_ok), 4) if cond_ok else None,
            }
            print(f"  {cond:<16} {acc:.4f}  d {delta:+.4f}  "
                  f"ret {row[cond]['retention_on_base_correct']}"
                  + (f"  b={mc['b']} c={mc['c']} p={mc['p']:.3g}" if mc else ""))
        out["table"][name] = row

    # ---------------- controls ----------------
    m1 = {n: models[n]["demo_correct"]["exact"] >= 0.80 for n in names}
    m2 = {}
    for n in names:
        r = out["table"][n]["sch_lead_zero"]
        ok = abs(r["delta"]) <= 0.03 and r["mcnemar"]["p"] > 0.05
        m2[n] = {"pass": ok, "delta": r["delta"], "p": r["mcnemar"]["p"]}
    m3 = {}
    for fam, d in query_preserved.items():
        m3[fam] = {"all_preserved": all(v == args.limit for v in d.values()),
                   "n_conditions": len(d), "min": min(d.values()) if d else None}
    out["checks"]["M1_ceiling"] = {"pass": all(m1.values()), "per_model": m1}
    out["checks"]["M2_null_control"] = {"pass": sum(v["pass"] for v in m2.values()) >= 4,
                                        "n_pass": sum(v["pass"] for v in m2.values()),
                                        "per_model": m2}
    out["checks"]["M3_query_preserved"] = {"pass": all(v["all_preserved"] for v in m3.values()),
                                           "per_family": m3}

    # ---------------- P1..P7 ----------------
    def count(cond: str, pred) -> dict:
        cells = {n: pred(out["table"][n][cond]) for n in names}
        return {"n_pass": sum(cells.values()), "n": len(cells), "pass": sum(cells.values()) >= 5,
                "per_model": cells}

    out["predictions"]["P1_schema_moves_large"] = {
        "per_condition": {c: count(c, lambda r: abs(r["delta"]) > 0.20) for c in SCHEMA},
        "note": "each schema condition must move > 20 points on >= 5/6 checkpoints",
        "all_conditions_pass": all(v["pass"] for v in
                                   [count(c, lambda r: abs(r["delta"]) > 0.20) for c in SCHEMA]),
    }
    p2 = {c: count(c, lambda r: abs(r["delta"]) < 0.05) for c in SMALL}
    out["predictions"]["P2_small_arithmetic_moves_little"] = {
        "per_condition": p2, "all_conditions_pass": all(v["pass"] for v in p2.values())}
    out["predictions"]["P3_random_intermediate"] = count(
        "ans_random", lambda r: -0.25 <= r["delta"] <= -0.10)
    out["predictions"]["P4_zeros_collapse"] = {
        "per_model": {n: models[n]["ans_zeros"]["exact"] for n in names},
        "pass": all(models[n]["ans_zeros"]["exact"] <= 0.25 for n in names)}
    small_vals = [abs(out["table"][n][c]["delta"]) for n in names for c in SMALL]
    schema_vals = [abs(out["table"][n][c]["delta"]) for n in names for c in SCHEMA]
    ratio = (mean(schema_vals) / mean(small_vals)) if mean(small_vals) > 0 else None
    out["predictions"]["P5_dissociation"] = {
        "mean_abs_small": round(mean(small_vals), 4),
        "mean_abs_schema": round(mean(schema_vals), 4),
        "ratio": round(ratio, 2) if ratio else None,
        "pass": ratio is not None and ratio >= 4.0}
    p6a = {n: abs(out["table"][n]["sch_lead_zero"]["delta"]) <= 0.03 for n in names}
    p6b = {n: (out["table"][n]["sch_arity2_w5"]["exact"]
               - out["table"][n]["sch_arity2"]["exact"]) <= 0.10 for n in names}
    out["predictions"]["P6_length_is_not_the_carrier"] = {
        "lead_zero_inert": {"n_pass": sum(p6a.values()), "pass": sum(p6a.values()) >= 5,
                            "per_model": p6a},
        "arity_survives_at_matched_length": {"n_pass": sum(p6b.values()),
                                             "pass": sum(p6b.values()) >= 5,
                                             "per_model": p6b},
        "pass": sum(p6a.values()) >= 5 and sum(p6b.values()) >= 5}
    out["predictions"]["P7_operand_order_free"] = count(
        "sch_scramble_lhs", lambda r: abs(r["delta"]) < 0.10)

    # ---------------- P8 base-9 stratified ----------------
    p8 = {}
    for n in names:
        fam = family[n]
        idx9 = nine[fam]
        for cond in ("demo_correct", "base9_demos"):
            vec = models[n][cond]["correct"]
            p8.setdefault(n, {})[cond] = {
                "no9": round(sum(vec[i] for i in range(len(vec)) if idx9[i] == 0)
                             / max(1, sum(1 for v in idx9 if v == 0)), 4),
                "has9": round(sum(vec[i] for i in range(len(vec)) if idx9[i] == 1)
                              / max(1, sum(1 for v in idx9 if v == 1)), 4),
                "n_no9": sum(1 for v in idx9 if v == 0),
                "n_has9": sum(1 for v in idx9 if v == 1),
            }
        p8[n]["base9_cost"] = {
            "no9": round(p8[n]["base9_demos"]["no9"] - p8[n]["demo_correct"]["no9"], 4),
            "has9": round(p8[n]["base9_demos"]["has9"] - p8[n]["demo_correct"]["has9"], 4),
        }
    out["predictions"]["P8_base9_vocabulary"] = {"per_model": p8, "descriptive": True}

    # ---------------- headline ----------------
    fam_means = {}
    for fam in sorted(set(family.values())):
        fs = [n for n in names if family[n] == fam]
        fam_means[fam] = {c: round(mean(out["table"][n][c]["exact"] for n in fs), 4)
                          for c in ORDER}
    out["family_means"] = fam_means
    out["headline"] = {
        "baseline": {f: fam_means[f]["demo_correct"] for f in fam_means},
        "small_arithmetic_mean_delta": {
            f: round(mean(out["table"][n][c]["delta"] for n in names
                          if family[n] == f for c in SMALL), 4) for f in fam_means},
        "schema_mean_delta": {
            f: round(mean(out["table"][n][c]["delta"] for n in names
                          if family[n] == f for c in SCHEMA), 4) for f in fam_means},
    }

    # ---------------- console summary ----------------
    print("\n=== controls ===")
    for k, v in out["checks"].items():
        print(f"  {k:<24} {'PASS' if v['pass'] else 'FAIL'}  "
              + (f"{v['n_pass']}/{len(v['per_model'])}" if "n_pass" in v else ""))
    print("\n=== predictions ===")
    for k, v in out["predictions"].items():
        if k == "P8_base9_vocabulary":
            print(f"  {k:<32} descriptive")
        elif k == "P1_schema_moves_large":
            det = ", ".join(f"{c.split('_',1)[1]}:{d['n_pass']}/6" for c, d in v["per_condition"].items())
            print(f"  {k:<32} {'PASS' if v['all_conditions_pass'] else 'FAIL'}  {det}")
        elif k == "P2_small_arithmetic_moves_little":
            det = ", ".join(f"{c.split('_',1)[1]}:{d['n_pass']}/6" for c, d in v["per_condition"].items())
            print(f"  {k:<32} {'PASS' if v['all_conditions_pass'] else 'FAIL'}  {det}")
        elif k == "P5_dissociation":
            print(f"  {k:<32} {'PASS' if v['pass'] else 'FAIL'}  "
                  f"small {v['mean_abs_small']} vs schema {v['mean_abs_schema']} = {v['ratio']}x")
        elif k == "P6_length_is_not_the_carrier":
            print(f"  {k:<32} {'PASS' if v['pass'] else 'FAIL'}  "
                  f"lead_zero {v['lead_zero_inert']['n_pass']}/6, arity_matched {v['arity_survives_at_matched_length']['n_pass']}/6")
        elif "n_pass" in v:
            print(f"  {k:<32} {'PASS' if v['pass'] else 'FAIL'}  {v['n_pass']}/{v['n']}")

    print("\n=== family means (per-condition accuracy, mean of 3 seeds) ===")
    print(f"{'condition':<18}" + "".join(f"{f:>10}" for f in fam_means))
    for c in ORDER:
        print(f"{c:<18}" + "".join(f"{fam_means[f][c]:>10.4f}" for f in fam_means))

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
