"""
Render the Phase-1 tables from `runs/p1_analysis.json` as markdown.

Every number in `P1_RESULT.md` comes from here, so the write-up cannot drift
from the machine-readable analysis.

A registered prediction whose scope fell below the prereg's minimum number of
valid bases is printed as `n/a` with the verdict `INCONCLUSIVE`; it is never
printed as FAIL, because it was not evaluated.

Usage:
  python scripts/p1_tables.py --analysis runs/p1_analysis.json
  python scripts/p1_tables.py --analysis runs/p1_analysis.json --section ladder
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SEEDS = ("911", "5150", "2718")
CURRICULA = ("sub1", "sub2", "sub3", "sub3v1")
ARMS = [f"{c}_cpt_s{s}" for c in CURRICULA for s in SEEDS]
BASES = [f"base_s{s}" for s in SEEDS]
K = [f"k{i}" for i in range(7)]
EXTRA = ["strat_b1", "strat_b2", "k6_wrong", "k6_capped", "k6_zeros",
         "indist", "indist_nat", "retention"]


def fmt(v) -> str:
    return "—" if v is None else f"{v:.4f}"


def esc(s) -> str:
    """Markdown table cells cannot contain a raw pipe."""
    return str(s).replace("|", "\\|")


def table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(esc(h) for h in header) + " |",
           "|" + "|".join(["---"] + [":---:" for _ in header[1:]]) + "|"]
    for r in rows:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)


def verdict(v) -> str:
    if v is None:
        return "n/a"
    return "**PASS**" if v else "**FAIL**"


def prediction_rows(P: dict) -> list[list[str]]:
    def result(key: str, text: str) -> str:
        return text if P[key].get("evaluable") else f"{text} — **not evaluable**"
    return [
        ["P1 shape", P["P1_shape"]["criterion"],
         result("P1_shape", f"{P['P1_shape']['n_pass']}/{P['P1_shape']['n']} seeds"),
         verdict(P["P1_shape"]["pass"])],
        ["P2 outside prior", P["P2_base_outside_prior"]["criterion"],
         result("P2_base_outside_prior",
                f"{P['P2_base_outside_prior']['n_pass']}/{P['P2_base_outside_prior']['n']} bases"),
         verdict(P["P2_base_outside_prior"]["pass"])],
        ["P3 k=0 floor", P["P3_k0_floor"]["criterion"],
         result("P3_k0_floor",
                f"{P['P3_k0_floor']['n_pass']}/{P['P3_k0_floor']['n']} arms "
                f"(bar {P['P3_k0_floor']['threshold']})"),
         verdict(P["P3_k0_floor"]["pass"])],
        ["P4 controls", P["P4_controls"]["criterion"],
         result("P4_controls",
                f"{P['P4_controls']['n_pass']}/{P['P4_controls']['n']} arms "
                f"(bar {P['P4_controls']['threshold']})"),
         verdict(P["P4_controls"]["pass"])],
        ["P5 joint coverage", P["P5_joint_coverage"]["criterion"],
         result("P5_joint_coverage",
                f"first {P['P5_joint_coverage']['n_pass_first']}/{P['P5_joint_coverage']['n']}, "
                f"second {P['P5_joint_coverage']['n_pass_second']}/{P['P5_joint_coverage']['n']}"),
         verdict(P["P5_joint_coverage"]["pass"])],
        ["P5 (demo-controlled)", "the same two conjuncts on data/sub_common_d1 (A3)",
         result("P5_joint_coverage",
                f"first {P['P5_joint_coverage']['demo_controlled_replication']['n_pass_first']}"
                f"/{P['P5_joint_coverage']['demo_controlled_replication']['n']}, "
                f"second {P['P5_joint_coverage']['demo_controlled_replication']['n_pass_second']}"
                f"/{P['P5_joint_coverage']['demo_controlled_replication']['n']}"),
         verdict(P["P5_joint_coverage"]["demo_controlled_replication"]["pass"])],
        ["P6 retention", P["P6_retention"]["criterion"],
         result("P6_retention",
                f"{P['P6_retention']['n_pass']}/{P['P6_retention']['n']} arms "
                f"(bar {P['P6_retention']['threshold']})"),
         verdict(P["P6_retention"]["pass"])],
        ["P7 d0 indist", P["P7_d0_indist"]["criterion"],
         result("P7_d0_indist",
                f"{P['P7_d0_indist']['n_pass']}/{P['P7_d0_indist']['n']} seeds"),
         verdict(P["P7_d0_indist"]["pass"])],
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="runs/p1_analysis.json")
    ap.add_argument("--section", default="all")
    args = ap.parse_args()
    A = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    T = A["table"]
    want = args.section
    void_arms = set(A.get("scope", {}).get("void_arms", []))
    void_bases = set(A.get("scope", {}).get("void_bases", []))

    def show(name: str) -> bool:
        return want in ("all", name)

    # ---------------- the whole ladder, every arm ----------------
    if show("ladder"):
        print("### The ladder, every arm (exact match on the common rows)\n")
        header = (["arm", "base"] + K
                  + ["strat_b1", "strat_b2", "k6_wrong", "k6_capped",
                     "k6_zeros", "indist", "indist_nat", "retention"])
        rows = []
        for a in ARMS:
            r = T.get(a, {})
            rows.append([f"`{a}`", "**VOID**" if a in void_arms else "valid"]
                        + [fmt(r.get(c, {}).get("exact")) for c in header[2:]])
        print(table(rows, header))
        print()

    # ---------------- family means ----------------
    if show("families"):
        print("### Curriculum means over the registered (valid) bases\n")
        header = ["curriculum"] + K + EXTRA
        rows = []
        for c in CURRICULA:
            fm = A["family_means"].get(c, {})
            rows.append([f"`{c}`"] + [fmt(fm.get(c2, {}).get("mean")) for c2 in header[1:]])
        print(table(rows, header))
        print()
        print("### Per-seed spread inside each curriculum (SD over the valid bases)\n")
        rows = []
        for c in CURRICULA:
            fm = A["family_means"].get(c, {})
            rows.append([f"`{c}`"] + [fmt(fm.get(c2, {}).get("sd")) for c2 in header[1:]])
        print(table(rows, header))
        print()

    # ---------------- the base checkpoints ----------------
    if show("bases"):
        print("### The three resized base checkpoints (pre-CPT)\n")
        header = (["checkpoint", "gate"] + K
                  + ["strat_b1", "strat_b2", "k6_wrong", "k6_capped",
                     "k6_zeros", "indist", "indist_nat", "retention"])
        rows = []
        for b in BASES:
            r = T.get(b, {})
            rows.append([f"`{b}`", "**VOID**" if b in void_bases else "valid"]
                        + [fmt(r.get(c, {}).get("exact")) for c in header[2:]])
        print(table(rows, header))
        print()

    # ---------------- the registered predictions ----------------
    if show("predictions"):
        v = A.get("predictions_verdict", {})
        print("### The registered predictions\n")
        if v.get("verdict") == "INCONCLUSIVE":
            print(f"> **Registered verdict: INCONCLUSIVE.** {v.get('reason', '')}\n")
            print("> `n/a` means *not evaluated*, not *failed*: the registered "
                  "scope requires >= 2 bases that passed the post-resize "
                  "manipulation gate.\n")
        else:
            print(f"> **Registered verdict: {v.get('verdict', 'EVALUABLE')}** "
                  f"({v.get('n_valid_bases')} valid bases).\n")
        print(table(prediction_rows(A["predictions"]),
                    ["prediction", "criterion", "result", "verdict"]))
        print()

    # ---------------- P5 detail ----------------
    if show("p5"):
        print("### P5 detail: the joint-coverage test\n")
        for label, block in (
                ("primary row set (data/sub_common)",
                 A["predictions"]["P5_joint_coverage"]),
                ("demo-controlled row set (data/sub_common_d1)",
                 A["predictions"]["P5_joint_coverage"]["demo_controlled_replication"])):
            print(f"**{label}**\n")
            rows = []
            for s in SEEDS:
                d = block["per_seed"].get(s)
                if not d:
                    continue
                gap = d["gap_sub3v1_b1_minus_b2"]
                second = d["sub3_minus_sub3v1_on_b2"]
                rows.append([
                    s, fmt(d["sub3v1_b1"]), fmt(d["sub3v1_b2"]),
                    "—" if gap is None else f"**{gap:+.4f}**",
                    "—" if d["gap_ci95"] is None else
                    f"[{d['gap_ci95'][0]:+.4f}, {d['gap_ci95'][1]:+.4f}]",
                    fmt(d["sub3_b1"]), fmt(d["sub3_b2"]),
                    "—" if second is None else f"{second:+.4f}",
                    "yes" if d["first_conjunct_pass"] else "no",
                    "yes" if d["second_conjunct_pass"] else "no"])
            print(table(rows, ["seed", "sub3v1 b1", "sub3v1 b2", "gap",
                               "gap 95% CI (A4, unpaired)",
                               "sub3 b1", "sub3 b2", "sub3 - sub3v1 on b2",
                               "conjunct 1", "conjunct 2"]))
            print()

    # ---------------- exploratory ----------------
    if show("exploratory"):
        E = A.get("exploratory", {})
        print("### EXPLORATORY, OUT OF CRITERION — all three bases, all 12 arms\n")
        print("> **This is NOT a registered verdict.** Amendment A6 "
              "(`P1_PREREG.json`), written before the Phase-1 read, adds it "
              "because the post-resize gate measures base quality, not the "
              "property this experiment is about. It may never be reported as "
              "a registered result.\n")
        print(table(prediction_rows(E),
                    ["prediction", "criterion", "result", "verdict"]))
        print()
        print("Base quality beside it (the covariate the gate actually "
              "measured):\n")
        rows = [[f"`{b}`", fmt((A.get("base_status", {}).get(b.replace("base_s", ""), {})
                               or {}).get("addition_k8_exact"))]
                for b in BASES]
        print(table(rows, ["base", "addition k=8 (post-resize)"]))
        print()

    # ---------------- digest: the exact numbers the write-up quotes ----------------
    if show("digest"):
        print("### Digest (the numbers the prose quotes)\n")
        print("scope: valid bases", A["scope"]["valid_bases"],
              "| void bases", A["scope"]["void_bases"],
              "| registered verdict", A.get("predictions_verdict", {}).get("verdict"))
        print("rescaled bars: P3 >=", A["amendment_a5_rescaling"]["arm_counts"]["P3"],
              "P4 >=", A["amendment_a5_rescaling"]["arm_counts"]["P4"],
              "P6 >=", A["amendment_a5_rescaling"]["arm_counts"]["P6"],
              "of", A["amendment_a5_rescaling"]["arm_counts"]["denominator"], "arms")
        print()
        print("base gate (addition k=8, 500 rows):")
        for s in SEEDS:
            b = A.get("base_status", {}).get(s, {})
            print(f"  s{s}: k8={fmt(b.get('addition_k8_exact'))} "
                  f"gate={b.get('gate_pass')} status={b.get('status')}")
        print()
        print("P1 ladder, per seed (d2=sub1, d1=sub2, d0=sub3, all at k=6):")
        for s, d in A["predictions"]["P1_shape"]["per_seed"].items():
            print(f"  s{s}: {fmt(d['d2_sub1'])} -> {fmt(d['d1_sub2'])} -> "
                  f"{fmt(d['d0_sub3'])}  shape_ok={d['shape_ok']}")
        print()
        print("P5 joint coverage, per seed (primary / demo-controlled):")
        for label, block in (
                ("primary", A["predictions"]["P5_joint_coverage"]),
                ("d1", A["predictions"]["P5_joint_coverage"]["demo_controlled_replication"])):
            for s, d in block["per_seed"].items():
                mc = d.get("mcnemar_sub3_vs_sub3v1_on_b2") or {}
                print(f"  {label} s{s}: sub3v1 b1={fmt(d['sub3v1_b1'])} "
                      f"b2={fmt(d['sub3v1_b2'])} gap={fmt(d['gap_sub3v1_b1_minus_b2'])} "
                      f"sub3 b1={fmt(d['sub3_b1'])} b2={fmt(d['sub3_b2'])} "
                      f"sub3-v2={fmt(d['sub3_minus_sub3v1_on_b2'])} "
                      f"mcnemar_p={mc.get('p')}")
        print()
        print("P7 indist / indist_nat (sub3), per seed:")
        for s, d in A["predictions"]["P7_d0_indist"]["per_seed"].items():
            print(f"  s{s}: indist={fmt(d['indist'])} indist_nat={fmt(d['indist_nat_supplementary'])}")
        print()
        print("P6 retention and P3 k=0, per arm:")
        for a in ARMS:
            r6 = A["predictions"]["P6_retention"]["per_arm"].get(a, {})
            r3 = A["predictions"]["P3_k0_floor"]["per_arm"].get(a, {})
            print(f"  {a}: retention={fmt(r6.get('retention'))} k0={fmt(r3.get('k0'))}")
        print()
        print("P4 controls: worst deviations and the zeros failure rate, per arm:")
        for a, d in A["predictions"]["P4_controls"]["per_arm"].items():
            print(f"  {a}: wrong-k6={fmt(d['wrong_minus_k6'])} "
                  f"capped-k6={fmt(d['capped_minus_k6'])} zeros={fmt(d['k6_zeros'])} "
                  f"pass={d['pass']}")
        print()
        print("exploratory (all 12 arms, 3 bases) — OUT OF CRITERION:")
        for k, v in A.get("exploratory", {}).items():
            if k == "note":
                continue
            vv = {True: "PASS", False: "FAIL", None: "n/a"}[v.get("pass")]
            if "n_pass_first" in v:
                detail = (f"first {v['n_pass_first']}/{v['n']}, "
                          f"second {v['n_pass_second']}/{v['n']}")
            else:
                detail = f"{v.get('n_pass')}/{v.get('n')}"
            print(f"  {k}: {vv}  {detail}")
        print()
        print("void arms (out of criterion), k=6 and retention:")
        for a in A["void_readout"]["arms"]:
            r = A["void_readout"]["table"].get(a, {})
            print(f"  {a}: k6={fmt(r.get('k6'))} retention={fmt(r.get('retention'))}")
        print()

    # ---------------- checks ----------------
    if show("checks"):
        print("### Manipulation checks\n")
        rows = [[k.split("_")[0], k, "**PASS**" if v.get("pass") else "**FAIL**"]
                for k, v in A["checks"].items()]
        print(table(rows, ["#", "check", "verdict"]))
        print()
        print("```json")
        print(json.dumps(A["checks"], indent=2))
        print("```")
        print()


if __name__ == "__main__":
    main()
