"""Out-of-criterion P1 diagnostics: the curriculum dose and the error anatomy.

Read-only. Every diagnostic number quoted in `P1_RESULT.md` §5 (dose match,
`d3 != 0` rates) and §6.5 (per-character profile, output lengths, hex
emissions, `indist` by query borrows) is printed here from the generated rows
and the one-shot eval JSONs.

    python scripts/p1_diagnostics.py            # all sections
    python scripts/p1_diagnostics.py --section dose
    python scripts/p1_diagnostics.py --section errors
    python scripts/p1_diagnostics.py --section indist
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA = "data/sub_common"
EVAL = "runs/p1_eval"
# The only base that passed the registered post-resize gate (A5/A6).
VALID = "911"


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_results(name, cell, eval_dir=EVAL):
    blob = json.load(open(Path(eval_dir) / f"{name}.json", encoding="utf-8"))
    return blob["models"][name]["results"][cell]


# ---------------------------------------------------------------- dose ----
def dose():
    print("== curriculum dose, measured on the generated training rows ==")
    print("   (borrow_count mix; leading magnitude digit d3 != 0; top column)")
    for tag, path in (
        ("sub1", "data/sub1_xfer/train.jsonl"),
        ("sub2", "data/sub2_xfer/train.jsonl"),
        ("sub3", "data/sub3_xfer/train.jsonl"),
        ("sub3v1", "data/sub3v1_xfer/train.jsonl"),
        ("h4", "data/h4_xfer/train.jsonl"),
        ("h6", "data/h6_xfer/train.jsonl"),
    ):
        p = Path(path)
        if not p.exists():
            print(f"  {tag:<7} MISSING {p}")
            continue
        counts, top, d3 = Counter(), 0, 0
        rows = read_jsonl(p)
        for r in rows:
            prof = r["meta"].get("borrow_profile") or r["meta"].get("carry_profile")
            if prof is None:
                counts = None
                break
            counts[sum(1 for v in prof if v >= 1)] += 1
            top += 1 if prof and prof[0] >= 1 else 0
            if len(r["answer"]) == 5 and r["answer"][1] != "0":
                d3 += 1
        n = len(rows)
        if counts is None:
            print(f"  {tag:<7} n={n} no profile key")
            continue
        mix = "  ".join(f"{k}:{v / n:.3f}" for k, v in sorted(counts.items()))
        print(f"  {tag:<7} n={n}  {{{mix}}}   d3!=0 {d3 / n:.3f}"
              f"   top-col {top / n:.3f}")


# -------------------------------------------------------------- errors ----
def scored_rows(cell, n):
    """The rows the evaluator scored, in evaluation order.

    The strata are subsets of the first 500 k=6 rows (the eval limit), not of
    all 2,000 generated rows.
    """
    k6_all = read_jsonl(f"{DATA}/test_k6/test.jsonl")
    if cell == "k6":
        return k6_all[:n]
    if cell in ("strat_b1", "strat_b2"):
        k6 = k6_all[:500]
        if cell == "strat_b1":
            return [r for r in k6 if all(v == 1 for v in r["meta"]["borrow_profile"])]
        return [r for r in k6 if any(v == 2 for v in r["meta"]["borrow_profile"])]
    return read_jsonl(f"{DATA}/test_{cell}/test.jsonl")[:n]


def profile(name, cell, eval_dir=EVAL):
    r = eval_results(name, cell, eval_dir)
    preds, corr = r["pred"], r["correct"]
    data = scored_rows(cell, len(preds))
    assert len(data) == len(preds), (name, cell, len(data), len(preds))
    pos_ok, sign_ok, lens_ok, hexes = [0] * 5, 0, 0, 0
    mag = Counter()
    for d, p, c in zip(data, preds, corr):
        a = d["answer"]
        lens_ok += len(p) == 5
        sign_ok += p[:1] == a[:1]
        for i in range(5):
            pos_ok[i] += i < len(p) and p[i] == a[i]
        if any(ch in "ABCDEF" for ch in p):
            hexes += 1
        if not c:
            try:
                pm = int(p[1:], 10) * (1 if p[0] == "0" else -1)
                am = int(a[1:], 10) * (1 if a[0] == "0" else -1)
                dm = abs(abs(pm) - abs(am))
                mag["<=2" if dm <= 2 else "3-20" if dm <= 20
                    else "21-200" if dm <= 200 else ">200"] += 1
            except ValueError:
                mag["unparsed"] += 1
    n = len(preds)
    print(f"  {name:<20} {cell:<10} n={n:<4} exact={r['exact']:.4f}"
          f"  lens={dict(sorted(Counter(len(p) for p in preds).items()))}")
    print(f"     5-char {lens_ok}/{n}  sign {sign_ok}/{n}"
          f"  per-pos {[round(x / n, 3) for x in pos_ok]} (sign,d3,d2,d1,d0)"
          f"  hex-containing outputs {hexes}")
    if n - sum(corr):
        print(f"     wrong={n - sum(corr)}  |pred|-|true| {dict(mag)}")


def errors():
    print("== per-character error profile (valid base s911) ==")
    for name, cells in (
        (f"sub3_cpt_s{VALID}", ("k6", "strat_b1", "strat_b2")),
        (f"sub3v1_cpt_s{VALID}", ("strat_b1", "strat_b2")),
        (f"sub1_cpt_s{VALID}", ("k6",)),
        (f"sub2_cpt_s{VALID}", ("k6",)),
    ):
        for cell in cells:
            profile(name, cell)


# -------------------------------------------------------------- indist ----
def indist():
    print("== indist / indist_nat, decomposed (valid base s911) ==")
    for name in (f"sub3_cpt_s{VALID}", f"sub3v1_cpt_s{VALID}",
                 f"sub1_cpt_s{VALID}", f"sub2_cpt_s{VALID}"):
        for cell in ("indist", "indist_nat"):
            r = eval_results(name, cell)
            data = scored_rows(cell, len(r["pred"]))
            assert len(data) == len(r["pred"]), (name, cell)
            by_qb = defaultdict(lambda: [0, 0])
            by_demo = defaultdict(lambda: [0, 0])
            sign_only = 0
            for d, p, c in zip(data, r["pred"], r["correct"]):
                m = d["meta"]
                by_qb[m["borrows"]][0] += c
                by_qb[m["borrows"]][1] += 1
                db = sum(1 for pr in m["demo_borrow_profiles"]
                         if any(v >= 2 for v in pr))
                by_demo[db][0] += c
                by_demo[db][1] += 1
                sign_only += (not c and len(p) == 5 and p[0] == d["answer"][0]
                              and p[1:] == d["answer"][1:])
            print(f"  {name:<20} {cell:<11} n={len(r['pred'])} exact={r['exact']:.4f}")
            print("     by query borrows:",
                  {k: "%d/%d" % tuple(v) for k, v in sorted(by_qb.items())})
            print("     by #demos with a borrow-2:",
                  {k: "%d/%d" % tuple(v) for k, v in sorted(by_demo.items())})


SECTIONS = {"dose": dose, "errors": errors, "indist": indist}


def main():
    global EVAL
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=("dose", "errors", "indist"))
    ap.add_argument("--eval_dir", default=EVAL)
    args = ap.parse_args()
    if args.eval_dir != EVAL:
        EVAL = args.eval_dir
    for name, fn in SECTIONS.items():
        if args.section in (None, name):
            fn()
            print()


if __name__ == "__main__":
    main()
