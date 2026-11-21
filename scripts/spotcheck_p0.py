"""Spot-check the numbers quoted in P0_RESULT.md against the analysis JSONs."""
import json

a = json.load(open("runs/p03_analysis.json"))
p4 = json.load(open("runs/p04_analysis.json"))
m = json.load(open("runs/p04_mcnemar.json"))

print("--- P0.3 (doc §5) ---")
print("G1 mean", a["comparisons"]["G1_state_H6_minus_A_c2ge1"]["mean_diff"])
print("G2 mean", a["comparisons"]["G2_depth_H6_minus_B_c2eq0"]["mean_diff"])
print("G3 mean", a["comparisons"]["G3_density_B_minus_H5_c2ge1"]["mean_diff"])
print("G3 collateral mean", a["comparisons"]["G3_collateral_B_minus_H5_c2eq0"]["mean_diff"])
print("marginal mean", a["comparisons"]["marginal_A_minus_B"]["mean_diff"])
print("manip mean", a["comparisons"]["G1_manip_H6_minus_A_c2eq0"]["mean_diff"])
print("verdict:", a["verdict"], "| registered:", a["verdict_registered_tree"]["registered_label"])
for g in ("G1_state", "G2_depth", "G3_density"):
    d = a["gates"][g]
    print(f"{g}: pass={d['pass']} thr_ok={d.get('threshold_ok')} sign={d.get('positive_seeds')}/3 guard_ok={d.get('guard_ok')}")

print("\n--- P0.4 (doc §6) ---")
s = p4["summary"]
print("k0 per seed", s["k0_per_seed"], "mean", s["k0_mean"], "ci", s["k0_seed_ci"])
print("k1 per seed", s["k1_per_seed"], "mean", s["k1_mean"])
print("k6 per seed", s["k6_per_seed"], "mean", s["k6_mean"])
print("verdict:", p4["verdict"])
print("gates:", {k: v for k, v in p4["gates"].items() if isinstance(v, bool)})
print("p04-h6 diff per k:", p4.get("p04_minus_h6_per_k"))
print("k1-k0 paired diffs:", [round(r["diff"], 3) for r in m["p04_k1_vs_k0"].values()])
print("k0 P04 vs H6 p:", [f"{r['mcnemar_p']:.2g}" for r in m["p04_vs_h6_by_k"]["k0"].values()])
