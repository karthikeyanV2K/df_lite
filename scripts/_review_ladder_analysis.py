"""Review helper: paired analysis of the common-row ladder re-score."""
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_rows(path, offset=0, limit=500):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset or not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


rows = load_rows("data/_review_common/test_k6/test.jsonl")
res = json.loads(Path("runs/_review_ladder_common.json").read_text(encoding="utf-8"))

experiments = ["H4", "H5", "H6"]
seeds = ["s1337", "s2024", "s7"]

print("=== native vs common exact ===")
for exp in experiments:
    for s in seeds:
        r = res["%s_%s" % (exp, s)]
        print("%s %-5s native %.4f common %.4f delta %+0.4f"
              % (exp, s, r["native"]["exact"], r["common"]["exact"],
                 r["common"]["exact"] - r["native"]["exact"]))

print()
print("=== ladder means ===")
for tag in ["native", "common"]:
    means = []
    for exp in experiments:
        vals = [res["%s_%s" % (exp, s)][tag]["exact"] for s in seeds]
        m = sum(vals) / 3
        sd = (sum((v - m) ** 2 for v in vals) / 2) ** 0.5
        means.append((m, sd, vals))
    print(tag, " | ".join("%s mean %.4f sd %.4f vals %s" % (e, m, sd, v)
                          for e, (m, sd, v) in zip(experiments, means)))

# Per-row features and stratified accuracy
def feats(r):
    prof = r["meta"]["carry_profile"]
    return {
        "twos": sum(1 for x in prof if x == 2),
        "lead": r["answer"][0],
        "profile": tuple(prof),
        "sum_units": (r["meta"]["a"] % 10) + (r["meta"]["b"] % 10) + (r["meta"]["c"] % 10),
    }

print()
print("=== feature mix (first 500) ===")
for tag, path in [("H4rows", "data/h4_xfer/test_k6/test.jsonl"),
                  ("H5rows", "data/h4b_xfer/test_k6/test.jsonl"),
                  ("H6rows", "data/h6_xfer/test_k6/test.jsonl"),
                  ("fresh", "data/_review_common/test_k6/test.jsonl")]:
    rs = load_rows(path)
    twos = Counter(feats(r)["twos"] for r in rs)
    lead = Counter(feats(r)["lead"] for r in rs)
    print("%-7s twos %s lead %s" % (tag, dict(sorted(twos.items())), dict(sorted(lead.items()))))

print()
print("=== H5 common-row accuracy by #carry==2 and lead digit (pooled seeds) ===")
# For each row index, correctness of each H5 seed; average.
h5_corr = {s: res["H5_%s" % s]["common"]["correct"] for s in seeds}
by_two = defaultdict(lambda: [0, 0])
by_lead = defaultdict(lambda: [0, 0])
for i, r in enumerate(rows):
    f = feats(r)
    for s in seeds:
        ok = h5_corr[s][i]
        by_two[f["twos"]][0] += ok
        by_two[f["twos"]][1] += 1
        by_lead[f["lead"]][0] += ok
        by_lead[f["lead"]][1] += 1
for k in sorted(by_two):
    a, n = by_two[k]
    print("twos=%d  n=%3d  acc %.3f" % (k, n // 3, a / n))
for k in sorted(by_lead):
    a, n = by_lead[k]
    print("lead=%s  n=%3d  acc %.3f" % (k, n // 3, a / n))

print()
print("=== paired McNemar d0 vs d1 on common rows ===")
for s in seeds:
    a = res["H5_%s" % s]["common"]["correct"]
    b = res["H6_%s" % s]["common"]["correct"]
    n01 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n10 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) else 0
    print("%s  d1-only %3d  d0-only %3d  chi2 %.1f  p~%.2g"
          % (s, n01, n10, chi, math.erfc(math.sqrt(chi / 2))))

print()
print("=== paired bootstrap: d0 - d1 on common rows (2000 resamples) ===")
rng = random.Random(12345)
for s in seeds:
    a = res["H5_%s" % s]["common"]["correct"]
    b = res["H6_%s" % s]["common"]["correct"]
    diffs = []
    n = len(a)
    for _ in range(2000):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    print("%s  diff %.3f  95%% [%.3f, %.3f]"
          % (s, sum(b[i] - a[i] for i in range(n)) / n,
             diffs[50], diffs[1949]))

print()
print("=== seed-level t CI for each rung (n=3, t=4.303) ===")
for tag in ["native", "common"]:
    for exp in experiments:
        vals = [res["%s_%s" % (exp, s)][tag]["exact"] for s in seeds]
        m = sum(vals) / 3
        sd = (sum((v - m) ** 2 for v in vals) / 2) ** 0.5
        se = sd / math.sqrt(3)
        print("%s %s mean %.3f  sd %.3f  t95 [%.3f, %.3f]"
              % (tag, exp, m, sd, m - 4.303 * se, m + 4.303 * se))
    for e1, e2 in [("H5", "H4"), ("H6", "H5")]:
        d = [res["%s_%s" % (e1, s)][tag]["exact"] - res["%s_%s" % (e2, s)][tag]["exact"]
             for s in seeds]
        m = sum(d) / 3
        sd = (sum((v - m) ** 2 for v in d) / 2) ** 0.5
        se = sd / math.sqrt(3)
        print("%s %s-%s mean %.3f  sd %.3f  t95 [%.3f, %.3f]"
              % (tag, e1, e2, m, sd, m - 4.303 * se, m + 4.303 * se))

print()
print("=== binomial CIs, n=500 ===")
for exp in experiments:
    for s in seeds:
        p = res["%s_%s" % (exp, s)]["common"]["exact"]
        se = math.sqrt(p * (1 - p) / 500)
        print("%s %-5s common %.3f  bin95 [%.3f, %.3f]"
              % (exp, s, p, p - 1.96 * se, p + 1.96 * se))
