"""Review helper: describe test-set composition by seed and depth."""
import json
from collections import Counter
from pathlib import Path


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


for name in ["h4_xfer", "h4b_xfer", "h6_xfer"]:
    print("=" * 64)
    print(name)
    rows = load("data/%s/test_k6/test.jsonl" % name)
    for tag, rs in [("all2000", rows), ("first500", rows[:500])]:
        cps = Counter(tuple(r["meta"]["carry_profile"]) for r in rs)
        nd = Counter(r["meta"]["carries"] for r in rs)
        lead = Counter(r["answer"][0] for r in rs)
        twos = Counter(sum(1 for x in r["meta"]["carry_profile"] if x == 2) for r in rs)
        print(" k6", tag, "n", len(rs), "depths", dict(sorted(nd.items())))
        print("   top profiles", dict(cps.most_common(6)))
        print("   per-row #carry==2", dict(sorted(twos.items())), "lead", dict(sorted(lead.items())))
    for split in ["test_indist"]:
        rows = load("data/%s/%s/test.jsonl" % (name, split))
        for tag, rs in [("all2000", rows), ("first500", rows[:500])]:
            print(" %s %s depths" % (split, tag), dict(sorted(Counter(r["meta"]["carries"] for r in rs).items())))
        dd = Counter()
        for r in rows[:500]:
            for d in r["meta"]["demo_carries"]:
                dd[d] += 1
        print(" indist demo depths first500", dict(sorted(dd.items())))
    tr = load("data/%s/train.jsonl" % name)
    q = Counter(r["meta"]["carries"] for r in tr)
    n = sum(q.values())
    print(" train query depths", {k: round(v / n, 4) for k, v in sorted(q.items())})
    dd2 = Counter()
    for r in tr:
        for d in r["meta"]["demo_carries"]:
            dd2[d] += 1
    tot = sum(dd2.values())
    print(" train demo depths", {k: round(v / tot, 4) for k, v in sorted(dd2.items())})
