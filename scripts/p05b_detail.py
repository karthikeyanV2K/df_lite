"""P0.5b failure-mode detail: what do the models actually emit?"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["h5_s1337", "h5_s2024", "h5_s7", "h6_s1337", "h6_s2024", "h6_s7"]
CELLS = ["k1:ans_w5", "k1:ans_w6", "k6:ans_w5", "k6:ans_w6", "k6:ans_w3"]

rows = {}
for fam in ("h5", "h6"):
    for k in (1, 2, 3, 6):
        rows[f"{fam}:k{k}"] = [json.loads(l) for l in
                               (ROOT / "data/p05b_geom" / f"{fam}_k{k}" / "test.jsonl")
                               .read_text(encoding="utf-8").splitlines()][:600]

print("=== length histogram and exact-format behaviour ===")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads((ROOT / f"runs/p05b_eval/{m}.json").read_text(encoding="utf-8"))
    print(f"\n--- {m} ---")
    for cell in CELLS:
        k = cell.split(":")[0][1:]
        rs = rows[f"{fam}:k{k}"]
        preds = blob["models"][m]["results"][cell]["pred"]
        answers = [r["answer"] for r in rs]
        lens = collections.Counter(len(p) for p in preds)
        fourdigit = sum(1 for p in preds if len(p) == 4 and all(c in "0123456789" for c in p))
        exact = sum(1 for p, a in zip(preds, answers) if p == a)
        startswith = sum(1 for p, a in zip(preds, answers) if p.startswith(a))
        contains = sum(1 for p, a in zip(preds, answers) if a in p)
        first = sum(1 for p, a in zip(preds, answers) if p == a[0])
        print(f"  {cell:<12} exact {exact:>3}/600  4digit {fourdigit:>3}  "
              f"starts_with_ans {startswith:>3}  contains_ans {contains:>3}  "
              f"==first_digit {first:>3}  lens {dict(sorted(lens.items()))}")

print("\n=== width-copy tests at k=6 ===")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads((ROOT / f"runs/p05b_eval/{m}.json").read_text(encoding="utf-8"))
    rs = rows[f"{fam}:k6"]
    answers = [r["answer"] for r in rs]
    for cell, wrapper in (("k6:ans_w5", "0"), ("k6:ans_w6", "00")):
        preds = blob["models"][m]["results"][cell]["pred"]
        copied = sum(1 for p, a in zip(preds, answers) if p == wrapper + a)
        trunc = sum(1 for p, a in zip(preds, answers) if p == a[-3:])
        print(f"  {m:<9} {cell:<10} pred=='{wrapper}'+ans {copied:>3}/600   "
              f"pred==ans[-3:] {trunc:>3}/600")

print("\n=== 1-char outputs: first-digit accuracy (lead_zero signature) ===")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads((ROOT / f"runs/p05b_eval/{m}.json").read_text(encoding="utf-8"))
    rs = rows[f"{fam}:k6"]
    answers = [r["answer"] for r in rs]
    for cell in ("k6:ans_w5", "k6:ans_w6"):
        preds = blob["models"][m]["results"][cell]["pred"]
        ones = [(p, a) for p, a in zip(preds, answers) if len(p) == 1]
        ok = sum(1 for p, a in ones if p == a[0])
        print(f"  {m:<9} {cell:<10} n(1char) {len(ones):>3}  first_digit_ok {ok:>3}")

print("\n=== k6:ans_w6 sample predictions ===")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads((ROOT / f"runs/p05b_eval/{m}.json").read_text(encoding="utf-8"))
    rs = rows[f"{fam}:k6"]
    preds = blob["models"][m]["results"]["k6:ans_w6"]["pred"]
    print(f"  {m:<9} " + "  ".join(f"{r['answer']}->{p!r}" for r, p in list(zip(rs, preds))[:4]))
