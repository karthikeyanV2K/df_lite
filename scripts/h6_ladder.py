"""Print the depth-distance ladder: k6 by CPT depth, paired by seed."""
import json
import math

h4 = json.load(open("runs/h4_results.json"))
h5 = json.load(open("runs/h5_results.json"))
h6 = json.load(open("runs/h6_results.json"))

print("depth distance: d2 = CPT<=1 carry (H4), d1 = CPT<=2 (H5), d0 = CPT<=3 (H6)")
print(f"{'seed':7s} {'d2':>7s} {'d1':>7s} {'d0':>7s}   mean")
rows = []
for s in ["s1337", "s2024", "s7"]:
    a, b, c = h4[s]["k6"], h5[s]["k6"], h6[s]["k6"]
    rows.append((a, b, c))
    print(f"{s:7s} {a:7.3f} {b:7.3f} {c:7.3f}   {sum([a,b,c])/3:.3f}")
means = [sum(r[i] for r in rows) / 3 for i in range(3)]
print(f"{'mean':7s} {means[0]:7.3f} {means[1]:7.3f} {means[2]:7.3f}")
print()
print("H6 k6 95% CIs (n=500):")
for s in ["s1337", "s2024", "s7"]:
    p = h6[s]["k6"]
    se = math.sqrt(p * (1 - p) / 500)
    print(f"  {s}: {p:.3f} [{max(0.0, p - 1.96 * se):.3f}, {min(1.0, p + 1.96 * se):.3f}]")
print()
print("H6 gate check:")
gates = {
    "ceiling k6>=0.90": [h6[s]["k6"] >= 0.90 for s in h6],
    "k0<=0.20": [h6[s]["k0"] <= 0.20 for s in h6],
    "|wrong-corr|<=0.10": [abs(h6[s]["k6_wrong"] - h6[s]["k6"]) <= 0.10 for s in h6],
    "indist>=0.80": [h6[s]["indist"] >= 0.80 for s in h6],
    "retention>=0.80": [h6[s]["retention"] >= 0.80 for s in h6],
}
for name, ok in gates.items():
    print(f"  {name}: {sum(ok)}/3 {ok}")
