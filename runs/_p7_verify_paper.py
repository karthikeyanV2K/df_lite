"""Cross-check every number quoted in PAPER.md section 5.5.2 against the
ARTEFACTS.

The paper quotes a table of 11 arms with 6 numbers each, plus the G3 and G5
readouts. Every one of those numbers is recomputed here from
runs/p7/*.json and compared with the text in PAPER.md.

A number in a paper that is not in the artefacts is a number that drifted.

Read-only. One-shot. Exit code 0 = every checked number agrees.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "p7"
PAPER = ROOT / "PAPER.md"

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def norm(s: str) -> str:
    """Normalise the paper's typography: bold markers, unicode minus,
    en-dashes, and whitespace."""
    s = s.replace("**", "").replace("\u2212", "-").replace("\u2013", "-")
    s = s.replace("\u2014", "-").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", s).strip()


def main() -> int:
    res = json.loads((RUNS / "p7_results.json").read_text(encoding="utf-8"))
    arms = res["arms"]
    comps = res["comparisons"]
    circuit = res["circuit"]
    g5 = res["g5"]

    text = PAPER.read_text(encoding="utf-8")
    # the section 5.5.2 arm table
    sec = text.split("### 5.5.2", 1)[1].split("### 5.5.3", 1)[0]

    print("=== the arm table in PAPER.md 5.5.2 ===")
    for line in sec.splitlines():
        if not line.startswith("|"):
            continue
        cells = [norm(c) for c in line.strip().strip("|").split("|")]
        if len(cells) < 8:
            continue
        name = cells[0]
        if name not in arms:
            continue
        s = arms[name]["summary"]
        c = comps.get(name)

        # loop
        want_loop = f"{s['loop_rate']:.1%}"
        check(f"{name} loop rate", cells[2] == want_loop,
              f"paper {cells[2]!r} vs artefact {want_loop!r}")
        # copy8
        want_c8 = f"{s['copy8']:.3f}"
        check(f"{name} copy8", cells[3] == want_c8,
              f"paper {cells[3]!r} vs artefact {want_c8!r}")
        if c is None:
            continue
        d = c["copy8_delta"]
        want_delta = f"{d['delta']:+.3f}".replace("+", "+")
        check(f"{name} delta copy8", cells[4] == want_delta,
              f"paper {cells[4]!r} vs artefact {want_delta!r}")
        want_ci = f"[{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]"
        check(f"{name} 95% CI", cells[5] == want_ci,
              f"paper {cells[5]!r} vs artefact {want_ci!r}")

        # prompts worse / identical
        c0 = json.loads((RUNS / "C0.json").read_text(encoding="utf-8"))["rows"]
        rows = json.loads((RUNS / f"{name}.json").read_text(
            encoding="utf-8"))["rows"]
        deltas = [b["copy8"] - a["copy8"] for a, b in zip(c0, rows)]
        worse = sum(1 for x in deltas if x > 0)
        better = sum(1 for x in deltas if x < 0)
        same = sum(1 for x in deltas if x == 0)
        ident = sum(a["text"] == b["text"] for a, b in zip(c0, rows))
        check(f"{name} prompts worse", cells[6] == f"{worse}/20",
              f"paper {cells[6]!r} vs artefact {worse}/20 "
              f"(better {better}, unchanged {same})")
        check(f"{name} identical to C0", cells[7] == f"{ident}/20",
              f"paper {cells[7]!r} vs artefact {ident}/20")

    print()
    print("=== the G3 / G5 / G4 readouts in PAPER.md 5.5.2 ===")
    sec2 = text.split("### 5.5.2", 1)[1].split("### 5.5.5", 1)[0]
    flat = norm(sec2)

    t3 = circuit["sets"]["top3"]
    p3 = circuit["sets"]["placebo3"]
    want_top3 = f"{abs(t3['gain_reduction']):.1%}"
    want_p3 = f"{abs(p3['gain_reduction']):.1%}"
    check("G3 top-3 gain reduction quoted", want_top3 in flat,
          f"expected {want_top3} to appear")
    check("G3 placebo gain reduction quoted", want_p3 in flat,
          f"expected {want_p3} to appear")

    ctl = g5["control_explicit"]
    t3g5 = g5["sets"]["top3"]
    want_p = f"{ctl['p_target_mean']:.3f}"
    want_p3g5 = f"{t3g5['p_target_mean']:.3f}"
    check("G5 control p(target) quoted", want_p in flat,
          f"expected {want_p}")
    check("G5 top-3 p(target) quoted", want_p3g5 in flat,
          f"expected {want_p3g5}")
    want_g = f"{ctl['greedy_is_copy_rate']:.3f}"
    want_g3 = f"{t3g5['greedy_is_copy_rate']:.3f}"
    check("G5 control greedy-is-copy quoted", want_g in flat,
          f"expected {want_g}")
    check("G5 top-3 greedy-is-copy quoted", want_g3 in flat,
          f"expected {want_g3}")

    # G4: 20/20 for every conditional arm
    g4 = res.get("g4_no_collateral") or {}
    for arm in ("C2a", "C2b", "C2c"):
        info = g4.get(arm, {})
        ident = info.get("prefix_identical")
        viol = info.get("n_violations")
        check(f"G4 {arm} prefix identical 20/20", ident == 20,
              f"artefact says {ident}")
        check(f"G4 {arm} zero violations", viol == 0, f"artefact says {viol}")

    print()
    print("=== the correction, stated consistently ===")
    check("the withdrawn claim is marked WITHDRAWN in the paper",
          "WITHDRAWN" in text)
    check("the corrected statement is present",
          "generic argmax attractor" in text)
    check("the abstract carries the correction",
          "we were wrong" in text.lower() or "we say so here" in text.lower())

    print()
    print("=" * 76)
    print(f"{PASS} passed, {FAIL} failed")
    print("=" * 76)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
