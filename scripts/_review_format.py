"""Review helper: true 4-digit format validity vs the character-only check."""
import json
from pathlib import Path

DIGITS = "0123456789ABCDEF"
res = json.loads(Path("runs/_review_ladder_common.json").read_text(encoding="utf-8"))
rows_native = {
    "H4": [json.loads(l) for l in Path("data/h4_xfer/test_k6/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:500],
    "H5": [json.loads(l) for l in Path("data/h4b_xfer/test_k6/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:500],
    "H6": [json.loads(l) for l in Path("data/h6_xfer/test_k6/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:500],
}
rows_common = [json.loads(l) for l in Path("data/_review_common/test_k6/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
for exp in ["H4", "H5", "H6"]:
    for seed in ["s1337", "s2024", "s7"]:
        for tag, rows in [("native", rows_native[exp]), ("common", rows_common)]:
            preds = res["%s_%s" % (exp, seed)][tag]["pred"]
            n = len(preds)
            len4 = sum(1 for p in preds if len(p) == 4)
            valid4 = sum(1 for p in preds if len(p) == 4 and all(c in DIGITS[:10] for c in p))
            charonly = sum(1 for p in preds if p and all(c in DIGITS[:10] for c in p))
            short = sum(1 for p in preds if len(p) < 4)
            long = sum(1 for p in preds if len(p) > 4)
            print("%s %-5s %-6s len4 %.3f valid4 %.3f charonly %.3f short %d long %d"
                  % (exp, seed, tag, len4 / n, valid4 / n, charonly / n, short, long))
