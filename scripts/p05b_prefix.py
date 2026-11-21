"""Is the ans_w6 two-character output a correct truncation?"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["h5_s1337", "h5_s2024", "h5_s7", "h6_s1337", "h6_s2024", "h6_s7"]

rows = {}
for fam in ("h5", "h6"):
    for k in (1, 2, 3, 6):
        rows[f"{fam}:k{k}"] = [json.loads(l) for l in
                               (ROOT / "data/p05b_geom" / f"{fam}_k{k}" / "test.jsonl")
                               .read_text(encoding="utf-8").splitlines()][:600]

print("=== ans_w6: is the 2-char output the correct 2-digit prefix? ===")
print(f"{'model':<9} {'k':>2} {'base pred[:2]':>14} {'w6==ans[:2]':>12} "
      f"{'w6[0]==ans[0]':>14} {'w6[1]==ans[1]':>14} {'n=2':>5}")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads((ROOT / f"runs/p05b_eval/{m}.json").read_text(encoding="utf-8"))
    for k in (1, 6):
        rs = rows[f"{fam}:k{k}"]
        answers = [r["answer"] for r in rs]
        bp = blob["models"][m]["results"][f"k{k}:base"]["pred"]
        wp = blob["models"][m]["results"][f"k{k}:ans_w6"]["pred"]
        pre = sum(1 for p, a in zip(bp, answers) if p[:2] == a[:2]) / 600
        two = sum(1 for p, a in zip(wp, answers) if p == a[:2]) / 600
        d0 = sum(1 for p, a in zip(wp, answers) if p[0:1] == a[0]) / 600
        d1 = sum(1 for p, a in zip(wp, answers) if p[1:2] == a[1]) / 600
        n2 = sum(1 for p in wp if len(p) == 2)
        print(f"{m:<9} {k:>2} {pre:>14.3f} {two:>12.3f} {d0:>14.3f} {d1:>14.3f} {n2:>5}")

print("\n=== ans_w5: the 4-char majority vs the 1-char minority ===")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads((ROOT / f"runs/p05b_eval/{m}.json").read_text(encoding="utf-8"))
    rs = rows[f"{fam}:k6"]
    answers = [r["answer"] for r in rs]
    wp = blob["models"][m]["results"]["k6:ans_w5"]["pred"]
    four = [(p, a) for p, a in zip(wp, answers) if len(p) == 4]
    one = [(p, a) for p, a in zip(wp, answers) if len(p) == 1]
    print(f"  {m:<9} 4char {len(four):>3} exact {sum(1 for p,a in four if p==a):>3} ({sum(1 for p,a in four if p==a)/max(1,len(four)):.3f})  "
          f"1char {len(one):>3} first-digit-ok {sum(1 for p,a in one if p==a[0]):>3}")

print("\n=== ans_w3: value truncation, but output stays 4 chars ===")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads((ROOT / f"runs/p05b_eval/{m}.json").read_text(encoding="utf-8"))
    rs = rows[f"{fam}:k6"]
    answers = [r["answer"] for r in rs]
    preds = blob["models"][m]["results"]["k6:ans_w3"]["pred"]
    four = sum(1 for p in preds if len(p) == 4)
    exact = sum(1 for p, a in zip(preds, answers) if p == a)
    print(f"  {m:<9} 4char {four:>3}/600  exact {exact:>3}/600")

print("\n=== ans_w6 at k=1: sample predictions ===")
for m in MODELS:
    fam = m.split("_")[0]
    blob = json.loads((ROOT / f"runs/p05b_eval/{m}.json").read_text(encoding="utf-8"))
    rs = rows[f"{fam}:k1"]
    preds = blob["models"][m]["results"]["k1:ans_w6"]["pred"]
    print(f"  {m:<9} " + "  ".join(f"{r['answer']}->{p!r}" for r, p in list(zip(rs, preds))[:5]))
