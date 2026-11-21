"""Review helper: accuracy by carry-value-2 count on the common rows."""
import json
from collections import defaultdict
from pathlib import Path

rows = [json.loads(l) for l in Path("data/_review_common/test_k6/test.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()]
res = json.loads(Path("runs/_review_ladder_common.json").read_text(encoding="utf-8"))
seeds = ["s1337", "s2024", "s7"]

for exp in ["H4", "H5", "H6"]:
    print("=" * 50)
    print(exp)
    for s in seeds:
        corr = res["%s_%s" % (exp, s)]["common"]["correct"]
        by = defaultdict(lambda: [0, 0])
        for r, ok in zip(rows, corr):
            t = sum(1 for x in r["meta"]["carry_profile"] if x == 2)
            by[t][0] += ok
            by[t][1] += 1
        print(s, {k: (round(v[0] / v[1], 3), v[1]) for k, v in sorted(by.items())})
    # pooled over seeds
    by = defaultdict(lambda: [0, 0])
    for s in seeds:
        corr = res["%s_%s" % (exp, s)]["common"]["correct"]
        for r, ok in zip(rows, corr):
            t = sum(1 for x in r["meta"]["carry_profile"] if x == 2)
            by[t][0] += ok
            by[t][1] += 1
    print("pooled", {k: (round(v[0] / v[1], 3), v[1]) for k, v in sorted(by.items())})
    # profile (1,1,1) only
    idx = [i for i, r in enumerate(rows) if tuple(r["meta"]["carry_profile"]) == (1, 1, 1)]
    for s in seeds:
        corr = res["%s_%s" % (exp, s)]["common"]["correct"]
        acc = sum(corr[i] for i in idx) / len(idx)
        print("  %s profile(1,1,1) n=%d acc %.3f" % (s, len(idx), acc))
