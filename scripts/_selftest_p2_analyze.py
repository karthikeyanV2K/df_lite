"""Selftest for scripts/p2_analyze.py: the VERDICTS must follow the registered
thresholds exactly.

The Phase-2 read is one-shot, so the analysis that judges it must be proven
first. This test writes SYNTHETIC accuracies (no model is scored) into a
temporary eval directory and checks that the script returns the registered
verdict for each scenario:

  A. a clean PASS world  (d2 < d1 < d0, controls inert, retention high)
  B. d1 below 0.80       -> P1 FAIL; the ORDERING still holds, so P3 PASS
  C. a control failure   -> P4 FAIL only
  D. a retention failure -> P5 FAIL only
  E. too FEW valid bases (1 of 3) -> every prediction n/a, never FAIL
  F. the ordering broken (d0 < d1) -> P3 FAIL (and P2 FAIL, d0 < 0.90)
  G. exactly TWO valid bases (1 VOID) -> STILL EVALUABLE (the prereg says
     "fewer than 2 valid" is not evaluable, so 2 valid is)

G exists because that sentence is easy to misread: M0b_min_bases in
P2_PREREG.json says "at least 2 of 3 bases must be valid. FEWER THAN 2 makes
the registered predictions NOT EVALUABLE". Two valid bases is exactly the
registered scope, so every prediction must get a real PASS/FAIL verdict and
must NOT be reported as n/a.

The real read set and the real checkpoints are never scored by this test.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [31415, 27182, 16180]
CELLS = ([f"k{k}" for k in range(7)]
         + ["k6_wrong", "k6_capped", "k6_zeros", "indist", "retention"])

FAILS: list[str] = []

# per-world: (h4 k6, h6 k6, h4 retention, h4 wrong-delta, void seeds)
WORLDS: dict[str, dict] = {
    "A": {"h4_k6": 0.85, "h6_k6": 0.95, "h4_ret": 1.00, "wrong_delta": 0.01,
          "void": []},
    "B": {"h4_k6": 0.50, "h6_k6": 0.95, "h4_ret": 1.00, "wrong_delta": 0.01,
          "void": []},
    "C": {"h4_k6": 0.85, "h6_k6": 0.95, "h4_ret": 1.00, "wrong_delta": 0.45,
          "void": []},
    "D": {"h4_k6": 0.85, "h6_k6": 0.95, "h4_ret": 0.80, "wrong_delta": 0.01,
          "void": []},
    "E": {"h4_k6": 0.85, "h6_k6": 0.95, "h4_ret": 1.00, "wrong_delta": 0.01,
          "void": [27182, 16180]},
    "F": {"h4_k6": 0.85, "h6_k6": 0.50, "h4_ret": 1.00, "wrong_delta": 0.01,
          "void": []},
    "G": {"h4_k6": 0.85, "h6_k6": 0.95, "h4_ret": 1.00, "wrong_delta": 0.01,
          "void": [16180]},
}


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}"
          + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def write_world(d: Path, world: str) -> None:
    cfg = WORLDS[world]
    for seed in SEEDS:
        names = [f"base_s{seed}", f"p2_h4_cpt_s{seed}", f"p2_h6_cpt_s{seed}"]
        for name in names:
            cells = {c: 0.0 for c in CELLS}
            if name.startswith("base"):
                # the pre-CPT base must be at 0 on the held-out composition
                cells["k6"] = 0.0
                cells["retention"] = 1.0
            elif "h4" in name:
                k6 = cfg["h4_k6"]
                cells["k6"] = k6
                cells["k6_wrong"] = round(k6 - cfg["wrong_delta"], 4)
                cells["k6_capped"] = round(k6 - 0.01, 4)
                cells["k6_zeros"] = 0.05
                cells["indist"] = 0.95
                cells["retention"] = cfg["h4_ret"]
            else:
                k6 = cfg["h6_k6"]
                cells["k6"] = k6
                cells["k6_wrong"] = round(k6 - 0.01, 4)
                cells["k6_capped"] = round(k6 - 0.01, 4)
                cells["k6_zeros"] = 0.05
                cells["indist"] = 0.96
                cells["retention"] = 1.0
            (d / f"{name}.json").write_text(
                json.dumps({name: cells}, indent=2), encoding="utf-8")


def run(d: Path, tag: str, status: Path) -> dict:
    out = d / f"analysis_{tag}.json"
    p = subprocess.run([sys.executable, str(ROOT / "scripts/p2_analyze.py"),
                        "--eval_dir", str(d), "--status", str(status),
                        "--out", str(out)],
                       capture_output=True, text=True, cwd=str(ROOT))
    if p.returncode != 0:
        print(p.stdout[-2500:])
        print(p.stderr[-2500:])
        raise SystemExit(f"p2_analyze.py failed on scenario {tag}")
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        for world, cfg in WORLDS.items():
            d = td / world
            d.mkdir()
            write_world(d, world)
            status = d / "status.json"
            status.write_text(json.dumps({
                str(s): {"status": ("VOID" if s in cfg["void"] else "valid"),
                         "void": s in cfg["void"],
                         "screened": True,
                         "observe1_k8_exact": 1.0}
                for s in SEEDS}, indent=2), encoding="utf-8")
            res = run(d, world, status)
            preds = res["predictions"]
            v = {k: p["verdict"] for k, p in preds.items()}
            print(f"\n== scenario {world} ==  valid bases: {res['valid_bases']}")
            for k, val in v.items():
                print(f"   {k:18s} {val}")

            if world == "A":
                for k in ("P1_capacity_d1", "P2_d0_ceiling", "P3_ordering",
                          "P4_controls", "P5_retention"):
                    check(f"A: {k} PASS", v[k] == "PASS")
            if world == "B":
                check("B: P1 FAIL", v["P1_capacity_d1"] == "FAIL")
                check("B: P2 still PASS", v["P2_d0_ceiling"] == "PASS")
                check("B: P3 still PASS (the ordering holds)",
                      v["P3_ordering"] == "PASS")
                check("B: P4 unaffected", v["P4_controls"] == "PASS")
                check("B: P5 unaffected", v["P5_retention"] == "PASS")
            if world == "C":
                check("C: P4 FAIL", v["P4_controls"] == "FAIL")
                check("C: P1 unaffected", v["P1_capacity_d1"] == "PASS")
                check("C: P3 unaffected", v["P3_ordering"] == "PASS")
            if world == "D":
                check("D: P5 FAIL", v["P5_retention"] == "FAIL")
                check("D: P1 unaffected", v["P1_capacity_d1"] == "PASS")
                check("D: P4 unaffected", v["P4_controls"] == "PASS")
            if world == "E":
                check("E: every prediction is n/a, never FAIL",
                      all(val == "n/a" for val in v.values()), str(v))
                check("E: only one valid base", res["valid_bases"] == [31415],
                      str(res["valid_bases"]))
            if world == "F":
                check("F: P3 FAIL (the ordering breaks)",
                      v["P3_ordering"] == "FAIL")
                check("F: P2 FAIL (d0 < 0.90)", v["P2_d0_ceiling"] == "FAIL")
                check("F: P1 unaffected", v["P1_capacity_d1"] == "PASS")
                check("F: P4 unaffected", v["P4_controls"] == "PASS")
            if world == "G":
                check("G: exactly two valid bases", res["valid_bases"] == [31415, 27182],
                      str(res["valid_bases"]))
                for k in ("P1_capacity_d1", "P2_d0_ceiling", "P3_ordering",
                          "P4_controls", "P5_retention"):
                    check(f"G: {k} is EVALUABLE (PASS, not n/a)", v[k] == "PASS")

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {FAILS}")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
