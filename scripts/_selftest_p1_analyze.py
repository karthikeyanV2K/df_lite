"""
Synthetic end-to-end test of `scripts/p1_analyze.py`.

The Phase-1 read is ONE-SHOT, so a logic bug in the analysis would silently
mis-report the result. This test builds fake eval JSONs with *known*
accuracies, runs the real analyzer on them, and checks that every registered
verdict comes out the way the registered criterion implies.

It writes only into the temp directory. It reads nothing from `runs/`.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\karth\AppData\Local\Temp\opencode\p1_an_selftest")
SEEDS = ("911", "5150", "2718")
CURRICULA = ("sub1", "sub2", "sub3", "sub3v1")
ARMS = [f"{c}_cpt_s{s}" for c in CURRICULA for s in SEEDS]
BASES = [f"base_s{s}" for s in SEEDS]

# The scenario we encode, per cell, as a target accuracy:
#   - the base knows nothing about subtraction (k6 = 0.00) -> P2 PASS
#   - sub1 (d2) collapses to 0.00, sub2 (d1) partial at 0.50,
#     sub3 (d0) at 0.95, sub3v1 (d0, no borrow-value 2) at 0.95
#     -> P1 shape PASS (0.00 < 0.50 < 0.95)
#   - k0 floor 0.00 -> P3 PASS
#   - controls identical to k6 -> P4 PASS
#   - sub3v1 on the borrow-1 stratum 0.95, on the borrow-2 stratum 0.00
#     (it never saw a borrow of 2) -> P5 first conjunct PASS (gap +0.95)
#   - sub3 on both strata 0.95 vs sub3v1 on b2 0.00 -> P5 second PASS
#   - retention 0.95 -> P6 PASS
#   - indist 0.95 -> P7 PASS
SCENARIO = {
    "k0": 0.00, "k1": 0.10, "k2": 0.20, "k3": 0.30, "k4": 0.40, "k5": 0.50,
    "k6": 0.95, "strat_b1": 0.95, "strat_b2": 0.95,
    "k6_wrong": 0.95, "k6_capped": 0.95, "k6_zeros": 0.00,
    "indist": 0.95, "indist_nat": 0.95, "retention": 0.95,
}
# the per-curriculum overrides that encode the ladder.  The controls are
# relative to the arm's OWN k6 (the registered criterion is |wrong-k6| <= 0.10),
# so a collapsed arm's controls collapse with it: that is what an intact
# selection circuit executing a broken operation looks like.
ARM_TARGET = {
    "sub1":  {"k6": 0.00, "strat_b1": 0.00, "strat_b2": 0.00,
              "k6_wrong": 0.00, "k6_capped": 0.00},
    "sub2":  {"k6": 0.50, "strat_b1": 0.50, "strat_b2": 0.50,
              "k6_wrong": 0.50, "k6_capped": 0.50},
    "sub3":  {"k6": 0.95, "strat_b1": 0.95, "strat_b2": 0.95,
              "k6_wrong": 0.95, "k6_capped": 0.95},
    "sub3v1": {"k6": 0.95, "strat_b1": 0.95, "strat_b2": 0.00,
               "k6_wrong": 0.95, "k6_capped": 0.95},
}
BASE_TARGET = {c: 0.00 for c in SCENARIO}


def synth_rows(target: float, n: int, seed: int) -> list[int]:
    """A deterministic 0/1 vector with exactly round(target*n) ones."""
    rng = random.Random(seed)
    ones = int(round(target * n))
    v = [1] * ones + [0] * (n - ones)
    rng.shuffle(v)
    return v


def build_model_entry(name: str, targets: dict, n: int, seed: int) -> dict:
    results = {}
    for cell, t in targets.items():
        results[cell] = {"n": n, "exact": round(t, 4),
                         "correct": synth_rows(t, n, seed + hash(cell) % 1000),
                         "pred": []}
    return {"path": "synthetic", "step": 0, "results": results}


def write_eval(d: Path, models: dict, cells: list[str]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    blob = {"data": "synthetic", "observe1": "synthetic", "limit": 500,
            "seed": 20261123, "cells": cells,
            "cell_sizes": {c: 500 for c in cells},
            "max_prompt": {c: 120 for c in cells},
            "cell_rows": {}, "models": models}
    for name, m in models.items():
        blob["cell_rows"][name] = {}
    (d / "synthetic.json").write_text(json.dumps(blob), encoding="utf-8")


# the synthetic base status: 911 and 2718 valid, 5150 VOID (the real case)
STATUS = {
    "911": {"status": "valid", "void": False, "addition_k8_exact": 0.974,
            "dash_in_prediction_rate": 0.0, "dash_argmax_rate": 0.0,
            "gate_pass": True},
    "5150": {"status": "VOID", "void": True, "addition_k8_exact": 0.900,
             "dash_in_prediction_rate": 0.0, "dash_argmax_rate": 0.0,
             "gate_pass": False},
    "2718": {"status": "valid", "void": False, "addition_k8_exact": 0.970,
             "dash_in_prediction_rate": 0.0, "dash_argmax_rate": 0.0,
             "gate_pass": True},
}


def split_by_validity(models: dict) -> tuple[dict, dict]:
    valid = {k: v for k, v in models.items()
             if not k.endswith("_s5150")}
    void = {k: v for k, v in models.items()
            if k.endswith("_s5150")}
    return valid, void


def run_analyzer(eval_dir: Path, eval_d1: Path, void_dir: Path, void_d1: Path,
                 status_file: Path, out: Path) -> dict:
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "p1_analyze.py"),
         "--eval_dir", str(eval_dir),
         "--eval_dir_d1", str(eval_d1),
         "--eval_dir_void", str(void_dir),
         "--eval_dir_void_d1", str(void_d1),
         "--base_status_file", str(status_file),
         "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit("analyzer failed")
    return json.loads(out.read_text(encoding="utf-8"))


def analyze(eval_dir: Path, eval_d1: Path, status_file: Path,
            tmp: Path, tag: str) -> dict:
    """Run the real analyzer on a synthetic eval dir and return its JSON."""
    empty_v = tmp / f"void_{tag}"
    empty_vd = tmp / f"void_d1_{tag}"
    empty_v.mkdir(exist_ok=True)
    empty_vd.mkdir(exist_ok=True)
    out = tmp / f"analysis_{tag}.json"
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "p1_analyze.py"),
         "--eval_dir", str(eval_dir),
         "--eval_dir_d1", str(eval_d1),
         "--eval_dir_void", str(empty_v),
         "--eval_dir_void_d1", str(empty_vd),
         "--base_status_file", str(status_file),
         "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(f"analyzer failed ({tag})")
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> None:
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)

    PRIMARY_CELLS = ([f"k{k}" for k in range(7)] + ["strat_b1", "strat_b2"]
                     + ["k6_wrong", "k6_capped", "k6_zeros"]
                     + ["indist", "indist_nat", "retention"])
    D1_CELLS = ["strat_b1", "strat_b2"]
    status_file = TMP / "status.json"
    status_file.write_text(json.dumps(STATUS), encoding="utf-8")

    models: dict = {}
    for i, a in enumerate(ARMS):
        cur = a.rsplit("_cpt_s", 1)[0]
        t = dict(SCENARIO)
        t.update(ARM_TARGET[cur])
        models[a] = build_model_entry(a, t, 500, 1000 + i)
    for i, b in enumerate(BASES):
        models[b] = build_model_entry(b, BASE_TARGET, 500, 2000 + i)

    write_eval(TMP / "eval", models, PRIMARY_CELLS)

    # the demo-controlled replication: same scenario, but the sub3v1 arm's
    # borrow-1 stratum is ALSO 0.95 and its borrow-2 stratum 0.00.
    models_d1: dict = {}
    for i, a in enumerate(ARMS):
        cur = a.rsplit("_cpt_s", 1)[0]
        t = {"strat_b1": ARM_TARGET[cur]["strat_b1"],
             "strat_b2": ARM_TARGET[cur]["strat_b2"]}
        models_d1[a] = build_model_entry(a, t, 500, 3000 + i)
    for i, b in enumerate(BASES):
        models_d1[b] = build_model_entry(b, {"strat_b1": 0.0, "strat_b2": 0.0}, 500, 4000 + i)
    write_eval(TMP / "eval_d1", models_d1, D1_CELLS)

    A = analyze(TMP / "eval", TMP / "eval_d1", status_file, TMP, "base")
    P = A["predictions"]

    print("=== scope / evaluability ===")
    sc = A["scope"]
    print(f"  valid bases {sc['valid_bases']}  void bases {sc['void_bases']}  "
          f"arms {sc['n_valid_arms']}")
    ok = (sc["valid_bases"] == ["911", "2718"]
          and sc["void_bases"] == ["5150"]
          and sc["n_valid_arms"] == 8
          and A["predictions_verdict"]["verdict"] == "EVALUABLE")
    print(f"  verdict={A['predictions_verdict']['verdict']}  "
          f"{'OK' if ok else 'MISMATCH'}")

    expected = {
        "P1_shape": True, "P2_base_outside_prior": True, "P3_k0_floor": True,
        "P4_controls": True, "P5_joint_coverage": True, "P6_retention": True,
        "P7_d0_indist": True,
    }
    print("\n=== verdict check ===")
    for k, want in expected.items():
        got = bool(P[k]["pass"])
        good = got == want
        ok &= good
        print(f"  {k:<26} expected {'PASS' if want else 'FAIL':<4} "
              f"got {'PASS' if got else 'FAIL':<4}  {'OK' if good else 'MISMATCH'}")

    print("\n=== P5 arithmetic check (seed 911) ===")
    d = P["P5_joint_coverage"]["per_seed"]["911"]
    print(f"  sub3v1 b1={d['sub3v1_b1']} b2={d['sub3v1_b2']} "
          f"gap={d['gap_sub3v1_b1_minus_b2']} (want +0.95)")
    print(f"  sub3 b1={d['sub3_b1']} b2={d['sub3_b2']} "
          f"sub3-sub3v1_on_b2={d['sub3_minus_sub3v1_on_b2']} (want +0.95)")
    ok &= abs(d["gap_sub3v1_b1_minus_b2"] - 0.95) < 0.02
    ok &= abs(d["sub3_minus_sub3v1_on_b2"] - 0.95) < 0.02

    print("\n=== P1 shape check (seed 911) ===")
    d = P["P1_shape"]["per_seed"]["911"]
    print(f"  d2(sub1)={d['d2_sub1']} d1(sub2)={d['d1_sub2']} d0(sub3)={d['d0_sub3']} "
          f"(want 0.00 / 0.50 / 0.95)")
    ok &= abs(d["d2_sub1"]) < 0.02 and abs(d["d1_sub2"] - 0.50) < 0.02 \
        and abs(d["d0_sub3"] - 0.95) < 0.02

    print("\n=== the negative case: flip sub3v1's borrow-2 stratum to 0.95 ===")
    # rebuild with sub3v1 doing WELL on b2 -> P5 must FAIL
    for i, a in enumerate(ARMS):
        cur = a.rsplit("_cpt_s", 1)[0]
        if cur == "sub3v1":
            models[a]["results"]["strat_b2"]["exact"] = 0.95
            models[a]["results"]["strat_b2"]["correct"] = synth_rows(0.95, 500, 7000 + i)
    write_eval(TMP / "eval", models, PRIMARY_CELLS)
    A2 = analyze(TMP / "eval", TMP / "eval_d1", status_file, TMP, "neg_p5")
    p5 = A2["predictions"]["P5_joint_coverage"]
    good = (not p5["pass"]) and p5["n_pass_first"] == 0
    ok &= good
    print(f"  P5 first-conjunct passes: {p5['n_pass_first']}/{p5['n']} (want 0), "
          f"P5 overall PASS={p5['pass']} (want False)  {'OK' if good else 'MISMATCH'}")

    print("\n=== the negative case: make the base know subtraction ===")
    for i, b in enumerate(BASES):
        models[b]["results"]["k6"]["exact"] = 0.95
        models[b]["results"]["k6"]["correct"] = synth_rows(0.95, 500, 8000 + i)
    write_eval(TMP / "eval", models, PRIMARY_CELLS)
    A3 = analyze(TMP / "eval", TMP / "eval_d1", status_file, TMP, "neg_p2")
    p2 = A3["predictions"]["P2_base_outside_prior"]
    good = (not p2["pass"])
    ok &= good
    print(f"  P2 PASS={p2['pass']} (want False)  {'OK' if good else 'MISMATCH'}")

    print("\n=== the negative case: break the control on 4 of 8 valid arms ===")
    for a in ("sub1_cpt_s911", "sub1_cpt_s2718",
              "sub2_cpt_s911", "sub2_cpt_s2718"):
        models[a]["results"]["k6_wrong"]["exact"] = min(
            1.0, models[a]["results"]["k6"]["exact"] + 0.5)
        models[a]["results"]["k6_wrong"]["correct"] = synth_rows(0.5, 500, 9000)
    write_eval(TMP / "eval", models, PRIMARY_CELLS)
    A5 = analyze(TMP / "eval", TMP / "eval_d1", status_file, TMP, "neg_p4")
    p4 = A5["predictions"]["P4_controls"]
    good = (p4["n_pass"] == 4 and p4["pass"] is False)
    ok &= good
    print(f"  P4 passes {p4['n_pass']}/{p4['n']} (want 4), "
          f"P4 PASS={p4['pass']} (want False)  {'OK' if good else 'MISMATCH'}")

    print("\n=== the INCONCLUSIVE rule: only ONE valid base ===")
    only911 = {s: (dict(v, void=(s != "911"), status="valid" if s == "911" else "VOID"))
               for s, v in STATUS.items()}
    status_1 = TMP / "status_1valid.json"
    status_1.write_text(json.dumps(only911), encoding="utf-8")
    A4 = analyze(TMP / "eval", TMP / "eval_d1", status_1, TMP, "one_valid")
    v4 = A4["predictions_verdict"]
    ps = [b.get("pass") for b in A4["predictions"].values()]
    good = (v4["verdict"] == "INCONCLUSIVE"
            and A4["predictions_evaluable"] is False
            and all(p is None for p in ps)
            and A4["exploratory"]["P1_shape"]["pass"] is not None)
    ok &= good
    print(f"  registered verdict={v4['verdict']} (want INCONCLUSIVE), "
          f"all registered pass=None={all(p is None for p in ps)} (want True), "
          f"exploratory still computed={A4['exploratory']['P1_shape']['pass'] is not None} "
          f"{'OK' if good else 'MISMATCH'}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "*** THERE IS A BUG ***"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
