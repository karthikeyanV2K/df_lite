"""Reviewer verification script - overlap analysis of h6_xfer (delete after use)."""
import json
from pathlib import Path


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def prof(a, b, c, base=10, w=3):
    carry = 0
    p = []
    for i in range(w):
        s = (a // base**i) % base + (b // base**i) % base + (c // base**i) % base + carry
        carry = s // base
        p.append(carry)
    return p


# exact all-carry pool size via DP over columns (fast, no 1e9 loop)
def all_carry_count(base=10, w=3):
    # ways[cin][cout] = # of digit triples (x,y,z in 0..base-1)^3 whose column carry-out = cout given carry-in cin
    ways = {cin: {cout: 0 for cout in range(0, 3)} for cin in range(0, 3)}
    for x in range(base):
        for y in range(base):
            for z in range(base):
                s = x + y + z
                for cin in range(0, 3):
                    co = (s + cin) // base
                    ways[cin][co] += 1
    # dp[cin] = number of prefixes realizing carry-in cin with ALL columns so far carrying
    dp = {0: 1}
    for _col in range(w):
        ndp = {}
        for cin, cnt in dp.items():
            for cout in range(1, 3):  # this column must carry
                ndp[cout] = ndp.get(cout, 0) + cnt * ways[cin][cout]
        dp = ndp
    return sum(dp.values())


pool_n = all_carry_count()
print("all-carry pool size (base 10, width 3):", pool_n)

d = Path("data/h6_xfer")
train = load(d / "train.jsonl")
tt_q = {(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"]) for r in train}
d3q = sum(1 for r in train if r["meta"]["carries"] == 3)
print("train depth-3 queries:", d3q)

# train demo triples (reconstructed from prompt lines)
td_set = set()
n_demo = 0
for r in train:
    b = r["meta"]["base"]
    for line in r["prompt"].splitlines()[:-1]:
        xs = line.split("=")[0].split("+")
        td_set.add(tuple(int(x, b) for x in xs))
        n_demo += 1
print("train demo lines:", n_demo, "unique:", len(td_set))

for k in [1, 6]:
    test = load(d / f"test_k{k}" / "test.jsonl")
    tq = [(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"]) for r in test]
    ovq = sum(1 for t in tq if t in tt_q)
    ovd = sum(1 for t in tq if t in td_set)
    print(f"test_k{k}: query-in-train-queries={ovq}  query-in-train-DEMOS={ovd}")

exp = 2000 * (1 - (1 - 1 / pool_n) ** d3q)
print(f"expected test_k6 query-in-train-queries under uniform model: {exp:.1f}")
exp_d = 2000 * (1 - (1 - 1 / pool_n) ** len(td_set))
print(f"expected query-in-train-demos: {exp_d:.1f}")

# also: H5 - confirm no depth-3 triple anywhere in train (queries or demos)
d5 = Path("data/h4b_xfer")
tr5 = load(d5 / "train.jsonl")
d3q5 = sum(1 for r in tr5 if r["meta"]["carries"] == 3)
d3d5 = sum(max(r["meta"]["demo_carries"], default=0) == 3 for r in tr5)
print("H5 train depth-3 queries:", d3q5, " rows with depth-3 demo:", d3d5)

# H5/H6/H4 test-row mutual disjointness (seed-pairing question)
for name, dd in [("H4", "data/h4_xfer"), ("H5", "data/h4b_xfer"), ("H6", "data/h6_xfer")]:
    t = load(Path(dd) / "test_k6" / "test.jsonl")
    s = {(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"]) for r in t}
    print(name, "test_k6 unique triples:", len(s))
h4 = {(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"]) for r in load("data/h4_xfer/test_k6/test.jsonl")}
h5 = {(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"]) for r in load("data/h4b_xfer/test_k6/test.jsonl")}
h6 = {(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"]) for r in load("data/h6_xfer/test_k6/test.jsonl")}
print("H4&H5:", len(h4 & h5), " H4&H6:", len(h4 & h6), " H5&H6:", len(h5 & h6))

# how many retention rows (observe1 test_k8 with carries>=3)?
ob = Path("data/observe1_xfer/test_k8/test.jsonl")
if ob.exists():
    rows = load(ob)
    hard = [r for r in rows if r["meta"]["carries"] >= 3]
    print("observe1 test_k8 rows:", len(rows), " carries>=3:", len(hard))
