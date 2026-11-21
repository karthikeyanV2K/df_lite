"""
Phase-1 analysis: evaluate the seven registered predictions from `P1_PREREG.json`
on the one-shot common-row read, plus the manipulation checks M0-M6.

Reads:
  runs/p1_eval/*.json          valid arms + valid resized bases, data/sub_common
  runs/p1_eval_d1/*.json       the same on data/sub_common_d1 (amendment A3)
  runs/p1_eval_void/*.json     VOID arms + VOID bases (amendment A5/A6)
  runs/p1_eval_void_d1/*.json  the same on data/sub_common_d1
  runs/p1_base_status.json     the post-resize gate verdict per base
  runs/observe1_s*_v20/resize_report.json   the append-only resize evidence
  data/sub_common{,d1}/meta.json            the generator audit + row inspection

Writes:
  runs/p1_analysis.json        every number, machine readable

Scope rules (binding, from the prereg):
  * A base that failed the post-resize manipulation gate has VOID arms.  Void
    arms are scored and reported with their metrics, and they enter NO
    registered criterion.
  * If fewer than 2 valid bases remain, the registered P1-P7 criteria are NOT
    EVALUABLE: the verdict is INCONCLUSIVE, never PASS and never FAIL
    (`P1_PREREG.json`, P2_fails precedent and amendment A6).
  * Amendment A6 adds one EXPLORATORY, out-of-criterion readout over all 12
    arms.  It is computed by the same function as the registered scope, so the
    two can never diverge in what they compute, and it is labelled so that it
    cannot be mistaken for a registered verdict.

Every observable is recomputed here from the eval JSONs; nothing is hand-typed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

SEEDS_ALL = ("911", "5150", "2718")
CURRICULA = ("sub1", "sub2", "sub3", "sub3v1")
ARMS_ALL = [f"{c}_cpt_s{s}" for c in CURRICULA for s in SEEDS_ALL]
BASES_ALL = [f"base_s{s}" for s in SEEDS_ALL]

LADDER_CELLS = [f"k{k}" for k in range(7)]
CELLS = (LADDER_CELLS
         + ["strat_b1", "strat_b2"]
         + ["k6_wrong", "k6_capped", "k6_zeros"]
         + ["indist", "indist_nat", "retention"])
D1_CELLS = ["strat_b1", "strat_b2"]

# The registered arm-count thresholds and their denominators (P1_PREREG.json).
REG_ARM_COUNT = {"P3": (10, 12), "P4": (9, 12), "P6": (10, 12)}
# The registered seed-level threshold (" >= 2 of 3 seeds").  Amendment A5 keeps
# the COUNT literal and shrinks only the denominator, so 2 is still 2.
REG_SEED_COUNT = 2
# The prereg's P2_fails precedent: the ladder needs >= 2 bases to be runnable.
REG_MIN_BASES = 2
BLOCK_SIZE = 128
ANSWER_TOKENS = 6          # 5-character field + newline


# --------------------------------------------------------------------------
# thresholds
# --------------------------------------------------------------------------
def scaled_arm_count(reg_id: str, n_now: int) -> int:
    """Amendment A5: proportional rescaling of a registered '>= k of 12'.

    Rounded UP so the rescale is never looser than the registered bar.
    """
    k, n_reg = REG_ARM_COUNT[reg_id]
    return math.ceil(k / n_reg * n_now)


# --------------------------------------------------------------------------
# base gate status
# --------------------------------------------------------------------------
def load_status(status_file: str | None) -> dict[str, dict]:
    """The post-resize manipulation-gate verdict for every registered base.

    `runs/p1_base_status.json` is the source of truth (written by
    `scripts/run_p1_bases.py`).  Without it, fall back to the resize reports.
    """
    out: dict[str, dict] = {}
    if status_file and Path(status_file).exists():
        blob = json.loads(Path(status_file).read_text(encoding="utf-8"))
        for s in SEEDS_ALL:
            v = blob.get(s)
            if v is None:
                out[s] = {"status": "missing", "void": True,
                          "note": "no entry in the base status file"}
            else:
                out[s] = dict(v)
                out[s]["void"] = bool(v.get("void"))
        return out
    for s in SEEDS_ALL:
        rep = Path(f"runs/observe1_s{s}_v20/resize_report.json")
        if not rep.exists():
            out[s] = {"status": "missing", "void": True,
                      "note": "no resize report: the base was never gated"}
            continue
        g = json.loads(rep.read_text(encoding="utf-8"))["gate"]
        ok = bool(g["gate_pass"])
        out[s] = {
            "status": "valid" if ok else "VOID",
            "void": not ok,
            "addition_k8_exact": g["addition_k8_exact"],
            "dash_in_prediction_rate": g["dash_in_prediction_rate"],
            "dash_argmax_rate": g["dash_argmax_rate"],
            "gate_pass": ok,
        }
    return out


def load_resize_reports() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for s in SEEDS_ALL:
        rep = Path(f"runs/observe1_s{s}_v20/resize_report.json")
        if rep.exists():
            out[s] = json.loads(rep.read_text(encoding="utf-8"))
    return out


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def binom_ci(p: float, n: int) -> list[float]:
    se = math.sqrt(max(p * (1 - p), 1e-12) / max(n, 1))
    return [round(max(0.0, p - 1.96 * se), 4), round(min(1.0, p + 1.96 * se), 4)]


def diff_prop_ci(p1: float, n1: int, p2: float, n2: int) -> list[float]:
    """Unpaired difference of proportions (amendment A4).

    The P5 strata are DISJOINT halves of the k=6 cell, so the difference of the
    two accuracies is an unpaired quantity; this is its 95% CI.
    """
    se = math.sqrt(max(p1 * (1 - p1), 1e-12) / max(n1, 1)
                   + max(p2 * (1 - p2), 1e-12) / max(n2, 1))
    return [round(p1 - p2 - 1.96 * se, 4), round(p1 - p2 + 1.96 * se, 4)]


def mcnemar(x: list[int], y: list[int]) -> dict:
    """Exact (binomial) McNemar on paired 0/1 outcomes: x vs y."""
    b = sum(1 for a, c in zip(x, y) if a == 1 and c == 0)
    c = sum(1 for a, c in zip(x, y) if a == 0 and c == 1)
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p": 1.0, "diff": 0.0, "n": len(x)}
    probs = [math.comb(n, k) for k in range(n + 1)]
    tail = sum(p for p in probs if p <= probs[b]) / (2 ** n)
    return {"b": b, "c": c, "p": min(1.0, tail),
            "diff": round((b - c) / max(len(x), 1), 4), "n": len(x)}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_dir(d: str | None) -> dict[str, dict]:
    """name -> {cell: {n, exact, correct, pred}} from every JSON in a dir."""
    models: dict[str, dict] = {}
    if not d or not Path(d).exists():
        return models
    for p in sorted(Path(d).glob("*.json")):
        if p.name.startswith("_"):
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        for name, m in blob.get("models", {}).items():
            models[name] = m["results"]
    return models


def load_cell_rows(d: str | None) -> dict[str, list]:
    if not d or not Path(d).exists():
        return {}
    for p in sorted(Path(d).glob("*.json")):
        if p.name.startswith("_"):
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        if blob.get("cell_rows"):
            return blob["cell_rows"]
    return {}


def load_metrics(arm: str) -> dict | None:
    f = Path("runs") / arm / "metrics.json"
    if not f.exists():
        return None
    blob = json.loads(f.read_text(encoding="utf-8"))
    if isinstance(blob, list) and blob:
        return blob[-1]
    if isinstance(blob, dict) and blob:
        return blob
    return None


# --------------------------------------------------------------------------
# the seven registered predictions, computed over one explicit scope
# --------------------------------------------------------------------------
def compute_predictions(seeds: tuple[str, ...], arms: list[str], bases: list[str],
                        get, get_d1,
                        p3_n: int, p4_n: int, p6_n: int,
                        scope: str) -> dict:
    """The seven registered predictions over one scope.

    The SAME function computes the registered scope and the exploratory,
    out-of-criterion scope, so the two cannot diverge in what they compute.
    Only the scope (which seeds/arms/bases) and the arm-count thresholds are
    passed in.  If fewer than two bases remain the blocks carry
    `evaluable = False` and `pass = None`: not evaluable, never a silent FAIL.
    """
    evaluable = len(seeds) >= REG_MIN_BASES and len(bases) >= REG_MIN_BASES
    n_seed = len(seeds)

    def acc(name: str, cell: str, g):
        r = g(name, cell)
        return None if r is None else r.get("exact")

    def corr(name: str, cell: str, g):
        r = g(name, cell)
        return None if r is None else r.get("correct")

    def size(name: str, cell: str, g):
        r = g(name, cell)
        return None if r is None else r.get("n")

    P: dict = {}

    # ---------------- P1: the ladder shape ----------------
    per: dict[str, dict] = {}
    for s in seeds:
        d2 = acc(f"sub1_cpt_s{s}", "k6", get)
        d1 = acc(f"sub2_cpt_s{s}", "k6", get)
        d0 = acc(f"sub3_cpt_s{s}", "k6", get)
        ok = (None not in (d2, d1, d0)
              and d2 <= 0.20 and d0 >= 0.90 and d2 < d1 < d0)
        per[s] = {"d2_sub1": d2, "d1_sub2": d1, "d0_sub3": d0,
                  "shape_ok": bool(ok)}
    n1 = sum(v["shape_ok"] for v in per.values())
    P["P1_shape"] = {
        "scope": scope,
        "criterion": "d2 <= 0.20 AND d0 >= 0.90 AND d2 < d1 < d0, on "
                     ">= 2 of 3 seeds (A5: count stays literal)",
        "per_seed": per, "n_pass": n1, "n": n_seed,
        "evaluable": evaluable,
        "pass": (n1 >= REG_SEED_COUNT) if evaluable else None,
    }

    # ---------------- P2: the base is outside the prior ----------------
    per = {}
    for b in bases:
        v = acc(b, "k6", get)
        per[b] = {"k6": v, "pass": (v is not None and v <= 0.20)}
    n2 = sum(v["pass"] for v in per.values())
    P["P2_base_outside_prior"] = {
        "scope": scope,
        "criterion": "pre-CPT k=6 exact <= 0.20 on every base in scope (3/3 "
                     "registered; 2/2 after A5)",
        "per_base": per, "n_pass": n2, "n": len(bases),
        "evaluable": evaluable,
        "pass": (n2 == len(bases)) if evaluable else None,
    }

    # ---------------- P3: the k=0 floor ----------------
    per = {}
    for a in arms:
        v = acc(a, "k0", get)
        per[a] = {"k0": v, "pass": (v is not None and v <= 0.20)}
    n3 = sum(v["pass"] for v in per.values())
    P["P3_k0_floor"] = {
        "scope": scope,
        "criterion": f"post-CPT k=0 exact <= 0.20 on >= {p3_n} of {len(arms)} arms",
        "per_arm": per, "n_pass": n3, "n": len(arms), "threshold": p3_n,
        "evaluable": evaluable,
        "pass": (n3 >= p3_n) if evaluable else None,
    }

    # ---------------- P4: the selection circuit ----------------
    per = {}
    for a in arms:
        k6 = acc(a, "k6", get)
        w = acc(a, "k6_wrong", get)
        cap = acc(a, "k6_capped", get)
        z = acc(a, "k6_zeros", get)
        dw = None if None in (k6, w) else round(w - k6, 4)
        dc = None if None in (k6, cap) else round(cap - k6, 4)
        ok = (dw is not None and dc is not None and z is not None
              and abs(dw) <= 0.10 and abs(dc) <= 0.10 and z <= 0.30)
        per[a] = {"k6": k6, "k6_wrong": w, "k6_capped": cap, "k6_zeros": z,
                  "wrong_minus_k6": dw, "capped_minus_k6": dc, "pass": bool(ok)}
    n4 = sum(v["pass"] for v in per.values())
    P["P4_controls"] = {
        "scope": scope,
        "criterion": "|k6_wrong-k6| <= 0.10 AND |k6_capped-k6| <= 0.10 AND "
                     f"k6_zeros <= 0.30, on >= {p4_n} of {len(arms)} arms",
        "per_arm": per, "n_pass": n4, "n": len(arms), "threshold": p4_n,
        "evaluable": evaluable,
        "pass": (n4 >= p4_n) if evaluable else None,
    }

    # ---------------- P5: joint coverage ----------------
    def p5_block(g) -> dict:
        per = {}
        for s in seeds:
            v1 = acc(f"sub3v1_cpt_s{s}", "strat_b1", g)
            v2 = acc(f"sub3v1_cpt_s{s}", "strat_b2", g)
            s1 = acc(f"sub3_cpt_s{s}", "strat_b1", g)
            s2 = acc(f"sub3_cpt_s{s}", "strat_b2", g)
            n1_ = size(f"sub3v1_cpt_s{s}", "strat_b1", g)
            n2_ = size(f"sub3v1_cpt_s{s}", "strat_b2", g)
            gap = None if None in (v1, v2) else round(v1 - v2, 4)
            ci = (diff_prop_ci(v1, n1_, v2, n2_)
                  if None not in (v1, v2, n1_, n2_) else None)
            second1 = None if None in (s1, v2) else round(s1 - v2, 4)
            second2 = None if None in (s2, v2) else round(s2 - v2, 4)
            ok1 = gap is not None and gap >= 0.20
            ok2 = (second1 is not None and second2 is not None
                   and second1 >= 0.20 and second2 >= 0.20)
            mc = None
            x, y = corr(f"sub3_cpt_s{s}", "strat_b2", g), corr(
                f"sub3v1_cpt_s{s}", "strat_b2", g)
            if x and y and len(x) == len(y):
                mc = mcnemar(x, y)
            per[s] = {
                "sub3v1_b1": v1, "sub3v1_b2": v2,
                "gap_sub3v1_b1_minus_b2": gap, "gap_ci95": ci,
                "sub3_b1": s1, "sub3_b2": s2,
                "sub3_minus_sub3v1_on_b2": second2,
                "sub3_b1_minus_sub3v1_b2": second1,
                "mcnemar_sub3_vs_sub3v1_on_b2": mc,
                "first_conjunct_pass": bool(ok1),
                "second_conjunct_pass": bool(ok2),
            }
        n_first = sum(v["first_conjunct_pass"] for v in per.values())
        n_second = sum(v["second_conjunct_pass"] for v in per.values())
        complete = sum(1 for v in per.values()
                       if v["gap_sub3v1_b1_minus_b2"] is not None)
        return {"per_seed": per, "n_pass_first": n_first,
                "n_pass_second": n_second, "n": n_seed,
                "evaluable": complete >= REG_MIN_BASES and len(seeds) >= REG_MIN_BASES,
                "pass": ((n_first >= REG_SEED_COUNT and n_second >= REG_SEED_COUNT)
                         if (complete >= REG_MIN_BASES and len(seeds) >= REG_MIN_BASES)
                         else None)}

    primary = p5_block(get)
    d1 = p5_block(get_d1)
    P["P5_joint_coverage"] = {
        "scope": scope,
        "criterion": "sub3v1(b1) - sub3v1(b2) >= +0.20 on >= 2 seeds (unpaired, "
                     "A4) AND sub3 >= sub3v1(b2) by >= +0.20 on both strata on "
                     ">= 2 seeds (paired McNemar on b2 reported)",
        **primary,
        "demo_controlled_replication": {
            "scope": f"{scope} / data/sub_common_d1",
            "what": "the same two conjuncts on the demo-controlled row set "
                    "(every demo borrow value = 1; queries free)",
            **d1,
        },
    }

    # ---------------- P6: retention of the old task ----------------
    per = {}
    for a in arms:
        v = acc(a, "retention", get)
        per[a] = {"retention": v, "pass": (v is not None and v >= 0.80)}
    n6 = sum(v["pass"] for v in per.values())
    P["P6_retention"] = {
        "scope": scope,
        "criterion": f"retention exact >= 0.80 on >= {p6_n} of {len(arms)} arms; "
                     "every arm reported",
        "per_arm": per, "n_pass": n6, "n": len(arms), "threshold": p6_n,
        "evaluable": evaluable,
        "pass": (n6 >= p6_n) if evaluable else None,
    }

    # ---------------- P7: the d0 arm installed the operation ----------------
    per = {}
    for s in seeds:
        v = acc(f"sub3_cpt_s{s}", "indist", get)
        nat = acc(f"sub3_cpt_s{s}", "indist_nat", get)
        per[s] = {"indist": v, "pass": (v is not None and v >= 0.80),
                  "indist_nat_supplementary": nat}
    n7 = sum(v["pass"] for v in per.values())
    P["P7_d0_indist"] = {
        "scope": scope,
        "criterion": "sub3 indist exact >= 0.80 on >= 2 of 3 seeds "
                     "(indist_nat reported beside it, A3)",
        "per_seed": per, "n_pass": n7, "n": n_seed,
        "evaluable": evaluable,
        "pass": (n7 >= REG_SEED_COUNT) if evaluable else None,
    }
    return P


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="runs/p1_eval")
    ap.add_argument("--eval_dir_d1", default="runs/p1_eval_d1")
    ap.add_argument("--eval_dir_void", default="runs/p1_eval_void")
    ap.add_argument("--eval_dir_void_d1", default="runs/p1_eval_void_d1")
    ap.add_argument("--base_status_file", default="runs/p1_base_status.json")
    ap.add_argument("--row_meta", nargs="+",
                    default=["data/sub_common/meta.json",
                             "data/sub_common_d1/meta.json"])
    ap.add_argument("--out", default="runs/p1_analysis.json")
    args = ap.parse_args()

    # ---------------- scope ----------------
    status = load_status(args.base_status_file)
    valid = tuple(s for s in SEEDS_ALL if not status[s]["void"])
    void = tuple(s for s in SEEDS_ALL if status[s]["void"])
    arms = [f"{c}_cpt_s{s}" for c in CURRICULA for s in valid]
    arms_v = [f"{c}_cpt_s{s}" for c in CURRICULA for s in void]
    bases = [f"base_s{s}" for s in valid]
    bases_v = [f"base_s{s}" for s in void]

    T = load_dir(args.eval_dir)
    TD = load_dir(args.eval_dir_d1)
    TV = load_dir(args.eval_dir_void)
    TVD = load_dir(args.eval_dir_void_d1)

    def merged(src: dict, other: dict) -> dict:
        out = dict(other)
        out.update(src)
        return out

    M = merged(T, TV)      # every model scored on data/sub_common
    MD = merged(TD, TVD)   # every model scored on data/sub_common_d1

    def get(name: str, cell: str):
        return T.get(name, {}).get(cell)

    def get_d1(name: str, cell: str):
        return TD.get(name, {}).get(cell)

    def get_any(name: str, cell: str):
        r = T.get(name, {}).get(cell)
        return r if r is not None else TV.get(name, {}).get(cell)

    def get_any_d1(name: str, cell: str):
        r = TD.get(name, {}).get(cell)
        return r if r is not None else TVD.get(name, {}).get(cell)

    out: dict = {
        "experiment": "P1 - subtraction ladder (out-of-family replication)",
        "prereg": "P1_PREREG.json",
        "sources": {"eval_dir": args.eval_dir, "eval_dir_d1": args.eval_dir_d1,
                    "eval_dir_void": args.eval_dir_void,
                    "eval_dir_void_d1": args.eval_dir_void_d1,
                    "base_status_file": args.base_status_file},
        "score_cells": CELLS,
        "scope": {"valid_bases": list(valid), "void_bases": list(void),
                  "valid_arms": arms, "void_arms": arms_v,
                  "n_valid_arms": len(arms), "n_void_arms": len(arms_v),
                  "registered_minimum_bases": REG_MIN_BASES},
        "base_status": {s: status[s] for s in SEEDS_ALL},
    }

    # ---------------- the tables ----------------
    for tag, src in (("table", M), ("table_d1", MD)):
        rows: dict[str, dict] = {}
        for name in sorted(src):
            row = {}
            for cell in CELLS:
                r = src[name].get(cell)
                if r is None:
                    continue
                acc = r.get("exact")
                row[cell] = {"n": r.get("n"), "exact": acc,
                             "ci": binom_ci(acc, r["n"]) if acc is not None else None}
            rows[name] = row
        out[tag] = rows

    # ---------------- the ladder, every arm ----------------
    out["ladder"] = {a: {c: get_any(a, c)["exact"] if get_any(a, c) else None
                         for c in CELLS} for a in ARMS_ALL}

    # ---------------- family means, valid seeds ----------------
    def fam_means(seeds: tuple[str, ...]) -> dict:
        fam: dict = {}
        for c in CURRICULA:
            fam[c] = {}
            for cell in LADDER_CELLS + ["strat_b1", "strat_b2", "k6_wrong",
                                        "k6_capped", "k6_zeros", "indist",
                                        "indist_nat", "retention"]:
                vals = []
                per_seed = {}
                for s in seeds:
                    r = get_any(f"{c}_cpt_s{s}", cell)
                    v = None if r is None else r["exact"]
                    per_seed[s] = v
                    if v is not None:
                        vals.append(v)
                if vals:
                    fam[c][cell] = {"mean": round(mean(vals), 4),
                                    "sd": round(stdev(vals), 4) if len(vals) > 1 else None,
                                    "per_seed": per_seed}
        return fam

    out["family_means"] = fam_means(valid)
    out["family_means_void"] = fam_means(void) if void else {}

    # ---------------- paired statistics ----------------
    ladder_pairs = {}
    for s in valid:
        for lo, hi in (("sub1", "sub2"), ("sub2", "sub3")):
            a_lo = get_any(f"{lo}_cpt_s{s}", "k6")
            a_hi = get_any(f"{hi}_cpt_s{s}", "k6")
            if not a_lo or not a_hi:
                continue
            ladder_pairs[f"s{s}:{hi}_vs_{lo}"] = {
                "exact_lo": a_lo["exact"], "exact_hi": a_hi["exact"],
                "delta": round(a_hi["exact"] - a_lo["exact"], 4),
                "mcnemar": mcnemar(a_hi["correct"], a_lo["correct"]),
            }
    out["ladder_pairs"] = ladder_pairs

    vs_base = {}
    for a in arms + arms_v:
        s = a.rsplit("_cpt_s", 1)[1]
        b = f"base_s{s}"
        if a not in M or b not in M:
            continue
        entry = {}
        for cell in ("k6", "retention"):
            x, y = M[a].get(cell), M[b].get(cell)
            if not x or not y:
                continue
            entry[cell] = {
                "arm_exact": x["exact"], "base_exact": y["exact"],
                "delta": round(x["exact"] - y["exact"], 4),
                "mcnemar": mcnemar(x["correct"], y["correct"]),
            }
        vs_base[a] = entry
    out["paired_vs_base"] = vs_base

    # ---------------- checks M0-M6 ----------------
    C: dict = {}

    C["M0_base_gate"] = {
        "pass": len(valid) >= REG_MIN_BASES,
        "n_valid": len(valid), "n_void": len(void),
        "required_bases": REG_MIN_BASES,
        "threshold_addition_k8": 0.95,
        "per_base": {s: status[s] for s in SEEDS_ALL},
        "note": "the registered post-resize manipulation gate. A failing base "
                "has VOID arms (P1_PREREG A5/A6). Fewer than 2 valid bases "
                "makes the registered predictions NOT EVALUABLE.",
    }

    reports = load_resize_reports()
    C["M1_resize_append_only"] = {
        "pass": bool(reports) and all(
            r["resize"]["new_char_id"] == 19
            and r["resize"]["appended"] and not r["resize"]["re_sorted"]
            and r["forward_ok"]
            and r["gate"]["dash_in_prediction_rate"] <= 0.005
            for r in reports.values()),
        "per_base": {s: {"from_vocab": r["resize"]["from_vocab"],
                         "to_vocab": r["resize"]["to_vocab"],
                         "new_char_id": r["resize"]["new_char_id"],
                         "appended": r["resize"]["appended"],
                         "re_sorted": r["resize"]["re_sorted"],
                         "sigma": round(r["resize"]["sigma"], 6),
                         "forward_ok": r["forward_ok"],
                         "post_resize_addition_k8": r["gate"]["addition_k8_exact"],
                         "dash_in_prediction_rate": r["gate"]["dash_in_prediction_rate"]}
                     for s, r in reports.items()},
        "note": "the report carries the POST-resize value; the pre/post "
                "neutrality measurement is in P1_PREREG A6(b) and AUDIT.md.",
    }

    missing_void = [n for n in arms_v + bases_v if n not in M]
    C["M1b_void_reported"] = {
        "pass": not missing_void,
        "void_arms": arms_v, "void_bases": bases_v,
        "missing_from_scoring": missing_void,
        "note": "void arms are scored and reported with their metrics, and "
                "enter no registered criterion (A5/A6).",
    }

    leaked = [a for a in arms if a.rsplit("_cpt_s", 1)[1] not in valid]
    C["M1c_no_void_leak"] = {
        "pass": not leaked,
        "arms_in_registered_scope": arms,
        "arms_with_void_base_in_scope": leaked,
        "note": "structural: the registered scope is built from valid bases "
                "only, so a void arm cannot enter a registered criterion.",
    }

    base_control = {}
    for b in bases + bases_v:
        v = get_any(b, "k6")
        base_control[b] = {"k6": None if v is None else v["exact"],
                           "pass": bool(v is not None and v["exact"] <= 0.20)}
    C["M2_base_control"] = {
        "pass": all(base_control[b]["pass"] for b in bases) if bases else False,
        "criterion": "the pre-CPT resized base must score <= 0.20 at k=6 on "
                     "the 3-borrow test (the composition must be outside the prior)",
        "per_base": base_control,
        "scope": "valid bases decide the verdict; void bases reported beside them",
    }

    metas = {}
    for m in args.row_meta:
        p = Path(m)
        if p.exists():
            metas[str(p)] = json.loads(p.read_text(encoding="utf-8"))
    fresh = {}
    for k, d in metas.items():
        a = d.get("audit", {})
        ch = a.get("checks", {})
        fresh[k] = {
            "audit_pass": bool(a.get("PASS")),
            "no_test_overlap": bool(ch.get("no_test_overlap")),
            "answer_roundtrip": bool(ch.get("answer_roundtrip")),
            "borrow_profile": bool(ch.get("borrow_profile")),
            "test_all_borrow": bool(ch.get("test_all_borrow")),
            "no_external_overlap": ch.get("no_external_overlap"),
            "n_forbidden": d.get("n_forbidden"),
            "forbid_from": d.get("forbid_from"),
            "demo_borrow_value": d.get("demo_borrow_value"),
            "seed": d.get("seed"),
        }
    rows_p = load_cell_rows(args.eval_dir)
    rows_d = load_cell_rows(args.eval_dir_d1)

    def qset(rows: dict, cells: list[str]) -> set:
        s = set()
        for c in cells:
            for q in rows.get(c, []) or []:
                s.add(tuple(q))
        return s

    q_p = qset(rows_p, ["k6"])
    q_d = qset(rows_d, D1_CELLS)
    cross = len(q_p & q_d) if q_p and q_d else None
    C["M3_row_freshness"] = {
        "pass": bool(fresh) and all(
            v["audit_pass"] and v["no_test_overlap"] and v["answer_roundtrip"]
            and v["borrow_profile"] and v["test_all_borrow"]
            and v["no_external_overlap"] is not False
            for v in fresh.values()) and (cross == 0 if cross is not None else True),
        "per_row_set": fresh,
        "cross_set_query_overlap_k6": cross,
        "n_primary_k6_queries": len(q_p), "n_demo_controlled_queries": len(q_d),
        "note": "the two row sets are generated with disjoint forbidden-query "
                "sets; the cross-set k=6 overlap is recomputed here from the "
                "evaluator's own cell_rows.",
    }

    max_prompt = {}
    eval_files = (sorted(Path(args.eval_dir).glob("*.json"))
                  if Path(args.eval_dir).exists() else [])
    for p in eval_files:
        if p.name.startswith("_"):
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        for c, v in (blob.get("max_prompt") or {}).items():
            max_prompt[c] = max(max_prompt.get(c, 0), v)
    mp = max(max_prompt.values()) if max_prompt else None
    C["M4_headroom"] = {
        "pass": bool(mp is not None and mp + ANSWER_TOKENS <= BLOCK_SIZE),
        "max_prompt_len": mp, "answer_tokens": ANSWER_TOKENS,
        "block_size": BLOCK_SIZE,
        "free_slots": None if mp is None else BLOCK_SIZE - mp,
        "per_cell": max_prompt,
        "note": "the 5-character answer plus its newline needs 6 slots; k=7 "
                "does not fit, exactly as in the addition family.",
    }

    metrics = {}
    for a in ARMS_ALL:
        m = load_metrics(a)
        metrics[a] = None if m is None else {
            "last_step": m.get("step"),
            "h4_val_exact": m.get("h4_val_exact"),
            "replay_val_exact": m.get("replay_val_exact"),
            "train_loss": m.get("train_loss"),
        }
    trained = all(m is not None and m["last_step"] is not None
                  and m["last_step"] >= 4500
                  and m["h4_val_exact"] is not None
                  and m["replay_val_exact"] is not None
                  for m in metrics.values())
    C["M5_arm_training"] = {
        "pass": trained, "per_arm": metrics,
        "criterion": "all 12 arms trained to >= step 4500 with h4_val_exact and "
                     "replay_val_exact recorded (the registered stopping rule "
                     "scores all 12 arms; void arms are trained too)",
    }

    need = ["k6", "strat_b1", "strat_b2", "retention"]
    incomplete = {}
    for name in arms + bases:
        miss = [c for c in need if name not in T or c not in T[name]]
        if miss:
            incomplete[name] = miss
    incomplete_d1 = {}
    for name in arms + bases:
        miss = [c for c in D1_CELLS if name not in TD or c not in TD[name]]
        if miss:
            incomplete_d1[name] = miss
    C["M5b_eval_completeness"] = {
        "pass": not incomplete and not incomplete_d1,
        "missing_primary_cells": incomplete,
        "missing_demo_controlled_cells": incomplete_d1,
        "note": "k4 is not part of the base-cell battery and is not required.",
    }

    demo_frac = {}
    for m in args.row_meta:
        p = Path(m).parent / "test_k6" / "test.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
                if l.strip()][:500]
        allone = 0
        b1 = b2 = 0
        for r in rows:
            profs = r["meta"].get("demo_borrow_profiles") or []
            if profs and all(all(v == 1 for v in pr) for pr in profs):
                allone += 1
            qp = r["meta"]["borrow_profile"]
            if all(v == 1 for v in qp):
                b1 += 1
            if any(v == 2 for v in qp):
                b2 += 1
        demo_frac[str(Path(m))] = {
            "n_rows": len(rows), "all_one_demo_fraction": round(allone / max(len(rows), 1), 4),
            "query_b1": b1, "query_b2": b2,
        }
    d1_key = next((k for k in demo_frac if "d1" in k), None)
    C["M6_demo_control"] = {
        "pass": bool(d1_key) and demo_frac[d1_key]["all_one_demo_fraction"] == 1.0
                and demo_frac[d1_key]["query_b1"] + demo_frac[d1_key]["query_b2"]
                == demo_frac[d1_key]["n_rows"]
                and demo_frac[d1_key]["query_b2"] > 0,
        "per_row_set": demo_frac,
        "note": "M6 measures the nuisance A3 identified: in the primary row set "
                "almost no k=6 row has all-1 demo borrow profiles, so the "
                "borrow-1 query stratum carries borrow-2 DEMOS. The "
                "demo-controlled set fixes every demo borrow value at 1 while "
                "leaving every query free, and must have 100% all-1 demos.",
    }

    out["checks"] = C
    out["run_complete"] = bool(C["M5b_eval_completeness"]["pass"])

    # ---------------- the registered predictions ----------------
    out["predictions"] = compute_predictions(
        valid, arms, bases, get, get_d1,
        p3_n=scaled_arm_count("P3", len(arms)),
        p4_n=scaled_arm_count("P4", len(arms)),
        p6_n=scaled_arm_count("P6", len(arms)),
        scope="REGISTERED (valid bases only)")

    evaluable = len(valid) >= REG_MIN_BASES
    out["predictions_evaluable"] = evaluable
    out["amendment_a5_rescaling"] = {
        "arm_counts": {"P3": scaled_arm_count("P3", len(arms)),
                       "P4": scaled_arm_count("P4", len(arms)),
                       "P6": scaled_arm_count("P6", len(arms)),
                       "denominator": len(arms),
                       "registered_denominator": 12},
        "seed_counts": {"literal": REG_SEED_COUNT,
                        "denominator": len(valid),
                        "registered_denominator": 3},
    }
    if evaluable:
        out["predictions_verdict"] = {
            "verdict": "EVALUABLE",
            "pass": {k: v["pass"] for k, v in out["predictions"].items()},
            "n_valid_bases": len(valid), "n_void_bases": len(void),
        }
    else:
        out["predictions_verdict"] = {
            "verdict": "INCONCLUSIVE",
            "reason": "NOT EVALUABLE AT THE REGISTERED SCOPE: "
                      f"{len(valid)} base(s) passed the registered post-resize "
                      f"manipulation gate ({list(valid)}) and the prereg's "
                      f"P2_fails precedent requires >= {REG_MIN_BASES} remaining "
                      "bases for the ladder to be runnable. The registered "
                      "P1-P7 criteria were therefore NOT evaluated: they were "
                      "neither confirmed nor refuted.",
            "n_valid_bases": len(valid), "n_void_bases": len(void),
            "void_bases": {s: status[s] for s in void},
            "registered_minimum_bases": REG_MIN_BASES,
        }

    # ---------------- the EXPLORATORY, out-of-criterion readout ----------------
    out["exploratory"] = compute_predictions(
        SEEDS_ALL, ARMS_ALL, BASES_ALL, get_any, get_any_d1,
        p3_n=scaled_arm_count("P3", len(ARMS_ALL)),
        p4_n=scaled_arm_count("P4", len(ARMS_ALL)),
        p6_n=scaled_arm_count("P6", len(ARMS_ALL)),
        scope="EXPLORATORY / OUT OF CRITERION (all three bases)")
    out["exploratory"]["note"] = (
        "OUT OF CRITERION. Amendment A6 (P1_PREREG.json), written before the "
        "Phase-1 read, adds this readout because the registered post-resize "
        "gate measures BASE QUALITY rather than the property this experiment "
        "is about. Two of three bases were voided by that gate, leaving one "
        "base where the prereg requires two, so the registered predictions "
        "are INCONCLUSIVE. This readout applies the registered thresholds to "
        "all 12 arms over all three bases. It is NOT a registered verdict and "
        "must never be reported as one. Each base's pre-CPT addition k=8 "
        "score is reported beside it (out['base_status']), so a reader can "
        "see how much base quality varied.")

    # ---------------- the VOID arms, reported with their metrics ----------------
    out["void_readout"] = {
        "note": "OUT OF CRITERION. These arms belong to a base that failed the "
                "post-resize manipulation gate. They are trained and scored "
                "because the registered stopping rule's default is 'All 12 "
                "arms are trained and scored' and a void arm is 'reported as "
                "void with its metrics'. They enter NO registered criterion, "
                "and the retention criterion is uninterpretable for them "
                "because their base starts below the floor it assumes.",
        "arms": arms_v, "bases": bases_v,
        "base_gate": {s: status[s] for s in void},
        "table": {a: {c: (get_any(a, c)["exact"] if get_any(a, c) else None)
                      for c in CELLS} for a in arms_v},
        "table_d1": {a: {c: (get_any_d1(a, c)["exact"] if get_any_d1(a, c) else None)
                         for c in D1_CELLS} for a in arms_v},
    }

    # ---------------- write ----------------
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== scope ===")
    print(f"  valid bases {list(valid)}   void bases {list(void)}")
    print(f"  valid arms {len(arms)}   void arms {len(arms_v)}")
    print(f"  models scored on the primary rows: {len(M)}")
    if not out["run_complete"]:
        print("\n*** WARNING: the eval JSONs are INCOMPLETE — this analysis is "
              "NOT the registered read ***")
    print("\n=== checks ===")
    for k, v in C.items():
        print(f"  {k:<26} {'PASS' if v.get('pass') else 'FAIL'}")
    print(f"\n=== registered predictions: {out['predictions_verdict']['verdict']} ===")
    for k, v in out["predictions"].items():
        tag = ("n/a" if v.get("pass") is None
               else ("PASS" if v["pass"] else "FAIL"))
        print(f"  {k:<26} {tag}")
    print("\n=== exploratory (OUT OF CRITERION, all bases) ===")
    for k, v in out["exploratory"].items():
        if k == "note":
            continue
        tag = ("n/a" if v.get("pass") is None
               else ("PASS" if v["pass"] else "FAIL"))
        print(f"  {k:<26} {tag}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
