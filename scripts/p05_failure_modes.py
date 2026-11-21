import collections
import json
from pathlib import Path

DATA = {"h5": "data/p05_schema/test_h5", "h6": "data/p05_schema/test_h6"}
MODELS = ["h5_s1337", "h5_s2024", "h5_s7", "h6_s1337", "h6_s2024", "h6_s7"]
CONDS = ["sch_ans_w3", "sch_ans_w5", "sch_no_equals", "sch_arity2",
         "sch_arity2_w5", "sch_lead_zero", "base9_demos", "ans_zeros"]

rows = {}
for fam, d in DATA.items():
    rows[fam] = [json.loads(l) for l in Path(d, "test.jsonl")
                 .read_text(encoding="utf-8").splitlines()][:600]

print("=== lead_zero: output-length collapse and first-digit accuracy ===")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads(Path(f"runs/p05_eval/{m}.json").read_text(encoding="utf-8"))
    preds = blob["models"][m]["results"]["sch_lead_zero"]["pred"]
    lens = collections.Counter(len(p) for p in preds)
    first_ok = sum(1 for p, r in zip(preds, rows[fam]) if p == r["answer"][0])
    print(f"  {m:<10} lens {dict(lens)}  pred==answer[0] {first_ok}/600  "
          f"pred==answer {sum(1 for p, r in zip(preds, rows[fam]) if p == r['answer'])}/600")

print("\n=== output format: fraction 4-digit base-10 (or base-16-legal) ===")
print(f"{'cond':<16}" + "".join(f"{m:>10}" for m in MODELS))
for c in CONDS:
    line = f"{c:<16}"
    for m in MODELS:
        fam = m.split("_")[0]
        blob = json.loads(Path(f"runs/p05_eval/{m}.json").read_text(encoding="utf-8"))
        preds = blob["models"][m]["results"][c]["pred"]
        ok = sum(1 for p in preds if len(p) == 4 and all(ch in "0123456789" for ch in p))
        line += f"{ok/600:>10.3f}"
    print(line)

print("\n=== nearest-miss rate: 4-digit output with |pred-true| <= 20 (arithmetic near-hit) ===")
for c in CONDS:
    line = f"{c:<16}"
    for m in MODELS:
        fam = m.split("_")[0]
        blob = json.loads(Path(f"runs/p05_eval/{m}.json").read_text(encoding="utf-8"))
        preds = blob["models"][m]["results"][c]["pred"]
        near = 0
        for p, r in zip(preds, rows[fam]):
            if len(p) == 4 and all(ch in "0123456789" for ch in p):
                if abs(int(p) - int(r["answer"])) <= 20:
                    near += 1
        line += f"{near/600:>10.3f}"
    print(line)

print("\n=== ans_zeros: what do models emit? ===")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads(Path(f"runs/p05_eval/{m}.json").read_text(encoding="utf-8"))
    preds = blob["models"][m]["results"]["ans_zeros"]["pred"]
    zero = sum(1 for p in preds if p == "0000")
    print(f"  {m:<10} '0000' {zero}/600  len-hist {dict(collections.Counter(len(p) for p in preds))}")
