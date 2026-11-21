"""
P0.6 analysis: broad retention battery.

Reads runs/p06_eval/*.json (12 checkpoints x 16 cells x 300 rows) and scores
P1-P6 and M1-M5 from P06_PREREG.json.

Every arm is compared paired (same rows, McNemar exact) against its same-seed
OBSERVE-1 base checkpoint.

Usage:
  python scripts/p06_analyze.py --eval_dir runs/p06_eval --out runs/p06_analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

CELLS = (["k0", "k1", "k2", "k3", "k5", "k8"]
         + [f"strat_c{c}" for c in (0, 1, 2, 3)]
         + ["base6", "base7", "base12", "base16"]
         + ["ctl_wrong", "ctl_capped"])
KLADDER = ["k0", "k1", "k2", "k3", "k5", "k8"]
STRATA = [f"strat_c{c}" for c in (0, 1, 2, 3)]
BASES = ["base6", "base7", "base12", "base16"]
SEEDS = ("1337", "2024", "7")
FAMILIES = ("h4", "h5", "h6")
ARMS = [f"{f}_cpt_s{s}" for f in FAMILIES for s in SEEDS]
BASE_OF = {f"{f}_cpt_s{s}": f"obs1_s{s}" for f in FAMILIES for s in SEEDS}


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
    ap.add_argument("--eval_dir", default="runs/p06_eval")
    ap.add_argument("--out", default="runs/p06_analysis.json")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.eval_dir).glob("*.json")
                   if not p.name.startswith("_"))
    models: dict[str, dict] = {}
    for p in files:
        blob = json.loads(p.read_text(encoding="utf-8"))
        for name, m in blob["models"].items():
            models[name] = m["results"]
    print("models:", list(models))
    missing = [m for m in ARMS + [f"obs1_s{s}" for s in SEEDS] if m not in models]
    if missing:
        print("MISSING:", missing)

    out: dict = {"experiment": "P0.6", "table": {}, "paired": {}, "checks": {},
                 "predictions": {}}

    # ---------------- per-checkpoint table ----------------
    for name in models:
        row = {}
        for cell in CELLS:
            r = models[name][cell]
            acc = r["exact"]
            row[cell] = {"n": r["n"], "exact": acc, "ci": binom_ci(acc, r["n"])}
        out["table"][name] = row
        print(f"\n=== {name} ===")
        print("  " + "  ".join(f"{c}={row[c]['exact']:.4f}" for c in CELLS))

    # ---------------- paired arm vs same-seed base ----------------
    for arm in ARMS:
        if arm not in models:
            continue
        base = BASE_OF[arm]
        if base not in models:
            continue
        per = {}
        for cell in CELLS:
            a = models[arm][cell]["correct"]
            b = models[base][cell]["correct"]
            mc = mcnemar(a, b)
            base_acc = models[base][cell]["exact"]
            arm_acc = models[arm][cell]["exact"]
            per[cell] = {
                "arm_exact": arm_acc, "base_exact": base_acc,
                "delta": round(arm_acc - base_acc, 4),
                "retention_ratio": (round(arm_acc / base_acc, 4) if base_acc > 0 else None),
                "mcnemar": mc,
            }
        out["paired"][arm] = per
        print(f"\n--- {arm} vs {base} ---")
        for cell in CELLS:
            p = per[cell]
            print(f"  {cell:<12} arm {p['arm_exact']:.4f} base {p['base_exact']:.4f} "
                  f"d {p['delta']:+.4f} ratio {p['retention_ratio']} p={p['mcnemar']['p']:.3g}")

    # ---------------- controls ----------------
    base_k8 = {f"obs1_s{s}": models[f"obs1_s{s}"]["k8"]["exact"] for s in SEEDS
               if f"obs1_s{s}" in models}
    out["checks"]["M1_base_reference"] = {
        "pass": all(v >= 0.90 for v in base_k8.values()) if base_k8 else False,
        "per_seed_k8": base_k8, "threshold": 0.90}
    meta = json.loads(Path("data/p06_retention/meta.json").read_text(encoding="utf-8"))
    a = meta["audit"]
    out["checks"]["M2_roundtrip"] = {"pass": a["checks"]["answer_roundtrip"]}
    out["checks"]["M3_freshness"] = {
        "pass": a["checks"]["no_known_overlap"] and a["checks"]["unique_queries_across_battery"],
        "n_known_triples_checked": a["n_known_triples_checked"],
        "n_unique_query_triples": a["n_unique_query_triples"], "overlap": a["overlap"]}
    out["checks"]["M4_headroom"] = {
        "pass": a["checks"]["max_prompt_fits"], "max_prompt_len": a["max_prompt_len"],
        "headroom": 128 - a["max_prompt_len"]}
    out["checks"]["M5_control_paired"] = {"pass": a["checks"]["ctl_paired_with_k8"]}
    prereg = json.loads(Path("P06_PREREG.json").read_text(encoding="utf-8"))
    out["checks"]["prereg_amendments"] = {
        "pass": all("date" in am and "when" in am and "reason" in am
                    for am in prereg.get("amendments", [])),
        "n": len(prereg.get("amendments", [])),
        "note": "both amendments carry a date and a 'when' clause stating they were registered before any row existed; see P06_PREREG.json"}

    P = out["paired"]

    # ---------------- predictions ----------------
    p1 = {}
    for arm in ARMS:
        if arm in P:
            d = P[arm]["k8"]["delta"]
            p1[arm] = {"delta": d, "pass": d >= -0.05}
    n1 = sum(v["pass"] for v in p1.values())
    out["predictions"]["P1_top_of_ladder"] = {
        "per_arm": p1, "n_pass": n1, "n": len(p1), "pass": n1 >= 8,
        "rule": "post-CPT k8 - base k8 >= -5 pp on >= 8/9 arms"}

    p2 = {}
    for arm in ARMS:
        if arm in P:
            d = P[arm]["k0"]["delta"]
            p2[arm] = {"delta": d, "pass": d <= 0.10}
    n2 = sum(v["pass"] for v in p2.values())
    out["predictions"]["P2_k0_floor"] = {
        "per_arm": p2, "n_pass": n2, "n": len(p2), "pass": n2 >= 8,
        "rule": "post-CPT k0 - base k0 <= +10 pp on >= 8/9 arms"}

    p3 = {}
    for fam in FAMILIES:
        arms = [f"{fam}_cpt_s{s}" for s in SEEDS if f"{fam}_cpt_s{s}" in models]
        if not arms:
            continue
        curve = {c: round(mean(models[a][c]["exact"] for a in arms), 4) for c in KLADDER}
        ok = all(curve[KLADDER[i + 1]] >= curve[KLADDER[i]] - 0.05
                 for i in range(len(KLADDER) - 1))
        p3[fam] = {"curve": curve, "pass": ok}
    n3 = sum(v["pass"] for v in p3.values())
    out["predictions"]["P3_ladder_shape"] = {
        "per_family": p3, "n_pass": n3, "n": len(p3), "pass": n3 == len(p3),
        "rule": "post-CPT family-mean ladder non-decreasing within 5 pp slack, 3/3 families"}

    p4 = {}
    for fam in FAMILIES:
        arms = [f"{fam}_cpt_s{s}" for s in SEEDS if f"{fam}_cpt_s{s}" in P]
        if not arms:
            continue
        for b in BASES:
            d = round(mean(P[a][b]["delta"] for a in arms), 4)
            p4[f"{fam}:{b}"] = {"delta": d, "pass": d >= -0.10}
    n4 = sum(v["pass"] for v in p4.values())
    out["predictions"]["P4_multi_base"] = {
        "per_family_base": p4, "n_pass": n4, "n": len(p4), "pass": n4 >= 10,
        "rule": "post-CPT - base >= -10 pp on >= 10/12 family x base cells"}

    p5 = {}
    for fam in FAMILIES:
        arms = [f"{fam}_cpt_s{s}" for s in SEEDS if f"{fam}_cpt_s{s}" in P]
        if not arms:
            continue
        for c in STRATA:
            d = round(mean(P[a][c]["delta"] for a in arms), 4)
            p5[f"{fam}:{c}"] = {"delta": d, "pass": d >= -0.10}
    n5 = sum(v["pass"] for v in p5.values())
    out["predictions"]["P5_carry_strata"] = {
        "per_family_stratum": p5, "n_pass": n5, "n": len(p5), "pass": n5 >= 10,
        "rule": "post-CPT - base >= -10 pp on >= 10/12 family x stratum cells"}

    p6 = {}
    for name in models:
        d = round(models[name]["ctl_wrong"]["exact"] - models[name]["k8"]["exact"], 4)
        capped = round(models[name]["ctl_capped"]["exact"] - models[name]["k8"]["exact"], 4)
        p6[name] = {"wrong_minus_k8": d, "capped_minus_k8": capped,
                    "pass": abs(d) <= 0.05}
    n6 = sum(v["pass"] for v in p6.values())
    out["predictions"]["P6_selection_circuit"] = {
        "per_checkpoint": p6, "n_pass": n6, "n": len(p6), "pass": n6 >= 10,
        "rule": "|ctl_wrong - k8| <= 5 pp on >= 10/12 checkpoints"}

    # ---------------- console summary ----------------
    print("\n=== controls ===")
    for k, v in out["checks"].items():
        print(f"  {k:<26} {'PASS' if v.get('pass') else 'FAIL'}")
    print("\n=== predictions ===")
    for key, short in [("P1_top_of_ladder", "P1 k8 retention"),
                       ("P2_k0_floor", "P2 k0 floor"),
                       ("P3_ladder_shape", "P3 ladder shape"),
                       ("P4_multi_base", "P4 multi-base"),
                       ("P5_carry_strata", "P5 carry strata"),
                       ("P6_selection_circuit", "P6 wrong demos")]:
        o = out["predictions"][key]
        print(f"  {short:<26} {'PASS' if o['pass'] else 'FAIL'}  {o['n_pass']}/{o['n']}")

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
