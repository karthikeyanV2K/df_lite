import json
from pathlib import Path

A = json.loads(Path("runs/p05_analysis.json").read_text(encoding="utf-8"))
MODELS = sorted(A["table"])
ORDER = ["demo_correct", "ans_p1", "ans_m1", "ans_p7", "ans_m7", "ans_p50",
         "ans_random", "ans_shuffled", "ans_zeros",
         "sch_ans_w3", "sch_ans_w5", "sch_no_equals", "sch_arity2",
         "sch_arity2_w5", "sch_scramble_lhs", "sch_lead_zero", "base9_demos"]

print("=== per-model accuracy ===")
print(f"{'cond':<18}" + "".join(f"{m:>10}" for m in MODELS))
for c in ORDER:
    print(f"{c:<18}" + "".join(f"{A['table'][m][c]['exact']:>10.4f}" for m in MODELS))

print("\n=== per-model delta vs baseline (pp) ===")
print(f"{'cond':<18}" + "".join(f"{m:>10}" for m in MODELS) + "   mean    range")
for c in ORDER[1:]:
    ds = [A["table"][m][c]["delta"] for m in MODELS]
    print(f"{c:<18}" + "".join(f"{d*100:>+10.1f}" for d in ds)
          + f"{sum(ds)/len(ds)*100:>+8.1f}{max(ds)*100:>+8.1f}/{min(ds)*100:>+.1f}" if False else
          f"{c:<18}" + "".join(f"{d*100:>+10.1f}" for d in ds)
          + f"{sum(ds)/len(ds)*100:>+8.1f}   [{min(ds)*100:+.1f},{max(ds)*100:+.1f}]")

print("\n=== Mcnemar p vs baseline (smallest / largest per condition) ===")
for c in ORDER[1:]:
    ps = [A["table"][m][c]["mcnemar"]["p"] for m in MODELS]
    print(f"  {c:<18} min {min(ps):.3g}  max {max(ps):.3g}")

print("\n=== P8 base9 stratified (accuracy on no-9 vs has-9 queries) ===")
for m, d in A["predictions"]["P8_base9_vocabulary"]["per_model"].items():
    b, g = d["demo_correct"], d["base9_demos"]
    print(f"  {m:<10} base no9 {b['no9']:.3f} has9 {b['has9']:.3f} (n {b['n_no9']}/{b['n_has9']}) | "
          f"base9 no9 {g['no9']:.3f} has9 {g['has9']:.3f} | cost no9 {d['base9_cost']['no9']*100:+.1f} "
          f"has9 {d['base9_cost']['has9']*100:+.1f}")

print("\n=== answer-width extremes per model (sch_ans_w3 / w5) ===")
for m in MODELS:
    t = A["table"][m]
    print(f"  {m:<10} baseline {t['demo_correct']['exact']:.4f}  w3 {t['sch_ans_w3']['exact']:.4f}"
          f"  w5 {t['sch_ans_w5']['exact']:.4f}  arity2 {t['sch_arity2']['exact']:.4f}"
          f"  arity2_w5 {t['sch_arity2_w5']['exact']:.4f}  lead0 {t['sch_lead_zero']['exact']:.4f}")

print("\n=== P5 robustness: ratio excluding base9_demos and sch_lead_zero ===")
small = ["ans_p1", "ans_m1", "ans_p7", "ans_m7"]
core = ["sch_ans_w3", "sch_ans_w5", "sch_no_equals", "sch_arity2"]
sv = [abs(A["table"][m][c]["delta"]) for m in MODELS for c in small]
cv = [abs(A["table"][m][c]["delta"]) for m in MODELS for c in core]
print(f"  small mean {sum(sv)/len(sv):.4f}  core schema mean {sum(cv)/len(cv):.4f}  ratio {(sum(cv)/len(cv))/(sum(sv)/len(sv)):.1f}x")
