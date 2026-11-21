"""Print the final in-distribution and retention read for every P0.3/P0.4 arm."""
import glob
import json
import os

rows = []
for pat in ("runs/p03_*/metrics.json", "runs/p04_cpt_*/metrics.json"):
    for p in sorted(glob.glob(pat)):
        name = os.path.dirname(p).replace("runs/", "")
        if "pilot" in name:
            continue
        m = json.load(open(p))
        last = m[-1]
        rows.append((name, last["step"] + 1, last["h4_val_exact"], last["replay_val_exact"]))

print(f"{'arm':<16}{'steps':>6}{'in_dist':>9}{'replay':>8}  gates")
for name, steps, ind, rep in rows:
    ok = "PASS" if ind >= 0.80 and rep >= 0.80 else "CHECK"
    print(f"{name:<16}{steps:>6}{ind:>9.3f}{rep:>8.3f}  {ok}")
