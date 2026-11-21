"""
P0.7 analysis: blocked seed design at d1 (CPT-run variance vs base quality).

Reads runs/p07_eval/*.json (6 arms x k=0..6, 500 rows each) and decomposes the
variance of the k=6 (d1 rung) score into a within-base component (two CPT runs
from the same base checkpoint) and a between-base component (the three block
means).

Usage:
  python scripts/p07_analyze.py --eval_dir runs/p07_eval --out runs/p07_analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

KS = ["k0", "k1", "k2", "k3", "k4", "k5", "k6"]
BLOCKS = {1337: ("h5_cpt_s1337", "h5_cpt_s9001"),
          2024: ("h5_cpt_s2024", "h5_cpt_s9002"),
          7: ("h5_cpt_s7", "h5_cpt_s9003")}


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
    ap.add_argument("--eval_dir", default="runs/p07_eval")
    ap.add_argument("--out", default="runs/p07_analysis.json")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.eval_dir).glob("*.json")
                   if not p.name.startswith("_"))
    models: dict[str, dict] = {}
    for p in files:
        blob = json.loads(p.read_text(encoding="utf-8"))
        for name, m in blob["models"].items():
            models[name] = m["results"]
    print("arms:", list(models))

    out: dict = {"experiment": "P0.7", "table": {}, "blocks": {}, "checks": {},
                 "predictions": {}}

    for name, res in models.items():
        out["table"][name] = {
            k: {"exact": res[k]["exact"], "ci": binom_ci(res[k]["exact"], res[k]["n"])}
            for k in KS if k in res}
        print(f"{name:<14} " + "  ".join(
            f"{k}={out['table'][name][k]['exact']:.4f}" for k in KS if k in out["table"][name]))

    # ---- C1: arm validity (training metrics) ----
    valid = {}
    for _, (old, new) in BLOCKS.items():
        mp = Path("runs") / new / "metrics.json"
        if not mp.exists():
            valid[new] = {"exists": False, "pass": False}
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))[-1]
        ok = m.get("h4_val_exact", 0) >= 0.80 and m.get("replay_val_exact", 0) >= 0.95
        valid[new] = {"exists": True, "final_h4_val": m.get("h4_val_exact"),
                      "final_replay_val": m.get("replay_val_exact"), "pass": ok}
    out["checks"]["C1_arm_validity"] = {"per_arm": valid,
                                        "pass": all(v["pass"] for v in valid.values())}

    # ---- C2: existing arms reproduce their historical k=6 on the new rows ----
    hist = {"h5_cpt_s1337": 0.498, "h5_cpt_s2024": 0.800, "h5_cpt_s7": 0.634}
    c2 = {}
    for name, h in hist.items():
        if name not in models:
            continue
        v = models[name]["k6"]["exact"]
        c2[name] = {"new_rows": v, "historical": h, "diff": round(v - h, 4),
                    "pass": abs(v - h) <= 0.05}
    n_c2 = sum(v["pass"] for v in c2.values())
    out["checks"]["C2_rows_comparable"] = {
        "per_arm": c2, "n_pass": n_c2, "n": len(c2),
        "pass": n_c2 >= len(c2) - 1 if c2 else False,
        "note": "historical values are H5_RESULT k=6 on the original rows; P0.2's fresh common-row ladder had mean 0.620 for d1"}

    meta = json.loads(Path("data/p07_common/meta.json").read_text(encoding="utf-8"))
    a = meta["audit"]
    out["checks"]["C3_overlap"] = {
        "pass": a["checks"]["no_train_overlap"],
        "n_train_triples_checked": a["n_train_triples_checked"],
        "query_overlap_vs_train": a["query_overlap_vs_train"]}

    # ---- variance decomposition at k=6 ----
    within_pairs = []
    block_means = []
    for blk, (old, new) in BLOCKS.items():
        if old not in models or new not in models:
            continue
        x_old = models[old]["k6"]["exact"]
        x_new = models[new]["k6"]["exact"]
        mc = mcnemar(models[new]["k6"]["correct"], models[old]["k6"]["correct"])
        sd_pair = abs(x_new - x_old) / math.sqrt(2)
        within_pairs.append(sd_pair)
        block_means.append(mean([x_old, x_new]))
        out["blocks"][str(blk)] = {
            "old": old, "new": new, "old_k6": x_old, "new_k6": x_new,
            "abs_diff": round(abs(x_new - x_old), 4),
            "signed_diff": round(x_new - x_old, 4),
            "sd_pair": round(sd_pair, 4), "block_mean": round(mean([x_old, x_new]), 4),
            "mcnemar_new_vs_old": mc}
        print(f"block {blk}: {old} {x_old:.4f} vs {new} {x_new:.4f} "
              f"|d|={abs(x_new-x_old):.4f} p={mc['p']:.3g}")

    within_sd = math.sqrt(mean([s ** 2 for s in within_pairs])) if within_pairs else None
    between_sd = stdev(block_means) if len(block_means) > 1 else None
    ratio = (within_sd / between_sd) if (within_sd and between_sd) else None

    verdict = None
    if within_sd is not None:
        if within_sd < 0.05:
            verdict = "base_quality_dominates"
        elif within_sd > 0.10:
            verdict = "cpt_stochasticity_dominates"
        else:
            verdict = "mixed_undetermined"

    out["predictions"]["variance_decomposition"] = {
        "within_base_sd": round(within_sd, 4) if within_sd is not None else None,
        "between_base_sd": round(between_sd, 4) if between_sd is not None else None,
        "ratio_within_over_between": round(ratio, 4) if ratio is not None else None,
        "per_block": out["blocks"],
        "decision_rule": "within < 0.05 -> base quality; > 0.10 -> CPT stochasticity; else mixed",
        "verdict": verdict}

    print(f"\nwithin-base SD  {within_sd if within_sd is None else round(within_sd,4)}")
    print(f"between-base SD {between_sd if between_sd is None else round(between_sd,4)}")
    print(f"verdict: {verdict}")

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
