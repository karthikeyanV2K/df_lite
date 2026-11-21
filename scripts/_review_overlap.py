"""Review helper: test/test row overlap and full-set feature mix."""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path


def rows(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


sets = {
    "H4": rows("data/h4_xfer/test_k6/test.jsonl"),
    "H5": rows("data/h4b_xfer/test_k6/test.jsonl"),
    "H6": rows("data/h6_xfer/test_k6/test.jsonl"),
    "fresh": rows("data/_review_common/test_k6/test.jsonl"),
}
keys = {k: {(r["meta"]["a"], r["meta"]["b"], r["meta"]["c"], r["meta"]["base"]) for r in v}
        for k, v in sets.items()}
for a, b in combinations(keys, 2):
    print("overlap %s/%s: %d" % (a, b, len(keys[a] & keys[b])))
print()
for name, v in sets.items():
    print(name, "n", len(v),
          "first500 twos", dict(sorted(Counter(sum(1 for x in r["meta"]["carry_profile"] if x == 2)
                                              for r in v[:500]).items())),
          "first500 lead", dict(sorted(Counter(r["answer"][0] for r in v[:500]).items())),
          "all twos", dict(sorted(Counter(sum(1 for x in r["meta"]["carry_profile"] if x == 2)
                                         for r in v).items())),
          "all lead", dict(sorted(Counter(r["answer"][0] for r in v).items())))
