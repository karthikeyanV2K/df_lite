"""Print the P0.2 paired comparisons needed for P02_RESULT.md."""
import json

a = json.load(open("runs/p02_analysis.json"))

print("=== k6 per family (mean, seed CI) ===")
for fam, prefix in (("h4_3k", "h4"), ("h4_5k", "p02_h45k"), ("h5", "h5"), ("h6", "h6")):
    vals = [a["table"][f"{prefix}_{s}"]["curve"][6] for s in ("s1337", "s2024", "s7")]
    m = sum(vals) / 3
    half = 4.303 * (sum((v - m) ** 2 for v in vals) / 2) ** 0.5 / 3 ** 0.5 if len(vals) > 1 else 0
    print(f"{fam:<7} k6 {vals}  mean {m:.4f}  seed CI [{m - half:.4f}, {m + half:.4f}]")

print("\n=== ordering pairs (per-seed exact McNemar) ===")
for label, d in a["comparisons"]["G_ordering"].items():
    print(f"--- {label}: {d['pair']}  sign {d['sign_seeds']}/{d['n_seeds']}  p<0.01 {d['p_seeds']}/{d['n_seeds']}")
    for s, r in d["per_seed"].items():
        print(f"    {s}: {r['exact_a']:.3f} vs {r['exact_b']:.3f}  diff {r['diff']:+.3f}  "
              f"b={r['b']} c={r['c']} p={r['p']:.3g}")

print("\n=== budget effect h4_5k - h4_3k (per k) ===")
eff = a["comparisons"]["G_budget_effect_h4_5k_minus_h4_3k"]
for k in sorted(eff, key=lambda x: int(x[1:])):
    d = eff[k]
    ps = "  ".join(f"{s} {r['diff']:+.3f} (b={r['b']}, c={r['c']}, p={r['p']:.3g})"
                   for s, r in d["per_seed"].items())
    print(f"  {k}: mean {d['mean_diff']:+.4f}  CI {d['seed_ci']}   {ps}")

print("\n=== indist (shared 6-demo replicate) per family ===")
for fam, prefix in (("h4_3k", "h4"), ("h4_5k", "p02_h45k"), ("h5", "h5"), ("h6", "h6")):
    vals = [a["table"][f"{prefix}_{s}"]["indist"] for s in ("s1337", "s2024", "s7")]
    print(f"{fam:<7} {vals}")
