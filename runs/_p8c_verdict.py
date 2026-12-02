"""COMPUTE P8c's verdict from the artefacts. The verdict is code, not narrative.

    python runs/_p8c_verdict.py

Reads (all produced by the kernels, all small):
    runs/p8/read.json           P8's registered read
    runs/p8/ckpt_summary.json   P8's compact checkpoint summary
    runs/p8_verdict.json        P8's own verdict (for G7's branch)
    runs/p8c/read.json          P8c's registered read
    runs/p8c/ckpt_summary.json  P8c's compact checkpoint summary
    runs/p8c/reversal_read.json P8c's frozen behavioural read
    runs/p8c/compare_read.json  OPTIONAL: a session that measured BOTH
                                endpoints together (the registered C3
                                comparison, "in ONE session")

Reads the thresholds from P8C_PREREG.json's "machine" block, so the verdict
cannot drift from the registration. Writes runs/p8c_verdict.json and prints
one table.

THE QUESTION THIS COMPUTER ANSWERS
-----------------------------------
P8's own registration says: "there is no constant-LR continuation arm in P8.
If G7 says RESTART_BUMP, that arm becomes mandatory before any causal
claim." This is that arm's verdict, and the decision rule that was
registered BEFORE the arm ran is implemented here, line by line.

A FAILED RUN'S NUMBER MAY APPEAR ONLY INSIDE A ROW MARKED AS A FAILED GATE
(the same rule P6's renderer and P8's verdict follow).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

PREREG = ROOT / "P8C_PREREG.json"
P8_READ = ROOT / "runs" / "p8" / "read.json"
P8_SUMMARY = ROOT / "runs" / "p8" / "ckpt_summary.json"
P8_VERDICT = ROOT / "runs" / "p8_verdict.json"
C_READ = ROOT / "runs" / "p8c" / "read.json"
C_SUMMARY = ROOT / "runs" / "p8c" / "ckpt_summary.json"
C_REVERSAL = ROOT / "runs" / "p8c" / "reversal_read.json"
C_COMPARE = ROOT / "runs" / "p8c" / "compare_read.json"
OUT = ROOT / "runs" / "p8c_verdict.json"

TASK_CELLS = tuple(
    f"test_{kind}_len{n}" for kind in ("D", "ID") for n in range(2, 9))


def need(path: pathlib.Path, what: str) -> dict:
    if not path.exists():
        print(f"MISSING {path}")
        print(f"{what} has not been produced yet, so there is no verdict to "
              "compute. Run the kernel first (P8_RUNBOOK.md).")
        raise SystemExit(2)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p8_read", default=str(P8_READ))
    ap.add_argument("--p8_summary", default=str(P8_SUMMARY))
    ap.add_argument("--p8_verdict", default=str(P8_VERDICT))
    ap.add_argument("--read", default=str(C_READ))
    ap.add_argument("--summary", default=str(C_SUMMARY))
    ap.add_argument("--reversal", default=str(C_REVERSAL))
    ap.add_argument("--compare", default=str(C_COMPARE))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    prereg = need(PREREG, "P8c's registration")
    M = prereg["machine"]
    p8_read = need(pathlib.Path(args.p8_read), "P8's read")
    p8_summ = need(pathlib.Path(args.p8_summary), "P8's summary")
    read = need(pathlib.Path(args.read), "P8c's read")
    summ = need(pathlib.Path(args.summary), "P8c's summary")
    reversal = need(pathlib.Path(args.reversal), "P8c's reversal read")
    p8_verdict = need(pathlib.Path(args.p8_verdict), "P8's verdict")

    compare_p = pathlib.Path(args.compare)
    compare = None
    if compare_p.exists():
        compare = json.loads(compare_p.read_text(encoding="utf-8"))

    gates: list[dict] = []

    def gate(gid, name, status, measured, threshold, why=""):
        gates.append({"id": gid, "name": name, "status": status,
                      "measured": measured, "threshold": threshold,
                      "why": why})

    p8_new_h = float(p8_read["harmonized"]["new"])
    c_old_h = float(read["harmonized"]["old"])
    c_new_h = float(read["harmonized"]["new"])
    c_improvement = float(read["harmonized"]["improvement"])

    # ---------------- C0 the estimator has not drifted ---------------
    calib = abs(c_old_h - M["old_harmonized_calibration"])
    gate("C0", "the estimator has not drifted since P4",
         "PASS" if calib <= M["old_harmonized_tolerance"] else "FAIL",
         f"|old {c_old_h:.6f} - P4 {M['old_harmonized_calibration']}| = "
         f"{calib:.6f}",
         f"<= {M['old_harmonized_tolerance']}",
         "a control that measures a different thing than the treatment is "
         "not a control")

    # ---------------- C1 the control arm is sound -------------------
    metrics = summ.get("metrics") or []
    post = [m for m in metrics if int(m["step"]) > int(M["start_step"])]
    lr_bad = []
    for m in post:
        lr = float(m.get("lr", float("nan")))
        want = M["constant_lr"]
        if not (abs(lr - want) <= want * M["constant_lr_rtol"]):
            lr_bad.append((int(m["step"]), lr))
    vals = [float(m["val_loss"]) for m in metrics]
    tok_sha = ((summ.get("tokenizer") or {}).get("sha256"))
    checks = {
        "final_step": int(summ.get("step", -1)) == int(M["target_step"]),
        "all_val_loss_finite": all(math.isfinite(v) for v in vals),
        "tokenizer_sha": tok_sha == M["tokenizer_sha256"],
        "rng_restored": summ.get("rng_restored") is True,
        "tokens_total": int(summ.get("tokens_total", -1))
                        == int(M["tokens_total"]),
        "resume_sha": ((summ.get("resume") or {}).get("sha256")
                       == M["craft_ckpt_sha256"]),
        "constant_lr": not lr_bad,
    }
    gate("C1", "the control arm is sound",
         "PASS" if all(checks.values()) else "FAIL",
         "; ".join(f"{k}={'ok' if v else 'BAD'}" for k, v in checks.items())
         + (f"; {len(lr_bad)} logged eval(s) with a non-constant lr"
            if lr_bad else ""),
         "all seven checks true",
         "the constant-floor arm is only a control if the floor really was "
         "constant and the data stream really did continue")

    # ---------------- C2 the constant floor helped too ---------------
    gate("C2", "the constant-floor continuation improved the model too",
         "PASS" if c_improvement >= M["improvement_min"] else "FAIL",
         f"improvement {c_improvement:+.6f} nats "
         f"({c_old_h:.6f} -> {c_new_h:.6f})",
         f">= {M['improvement_min']}",
         "if the extra tokens helped under a constant floor, the tokens did "
         "work; if they did not, P8's gain was the schedule")

    # ---------------- C3 the comparison that answers the question ----
    # The registered comparison is "in ONE session". If a comparison read
    # exists (a session that measured BOTH endpoints together), it is used
    # and that is the registered measurement. If not, the two arms' own
    # deterministic reads are used and the fact that they came from two
    # sessions is DISCLOSED - never silently passed off as a one-session
    # measurement.
    if compare is not None:
        delta = float(compare["harmonized"]["improvement"])
        c3_source = (f"runs/p8c/compare_read.json - both endpoints measured "
                     f"in ONE session")
    else:
        delta = p8_new_h - c_new_h
        c3_source = ("the two arms' own reads (the deterministic "
                     "fixed-window estimator, 20 windows, seed 12345), "
                     "assembled from TWO sessions; runs/p8c/compare_read.json "
                     "would make it a one-session measurement")
    thr = M["c3_branch_threshold"]
    if abs(delta) <= thr:
        branch = "NOT_SEPARABLE"
        branch_why = ("the two schedules ended in the same place. The tokens "
                      "are the plausible cause and the restart added nothing "
                      "measurable.")
    elif delta < -thr:
        branch = "SCHEDULE_ADVANTAGE"
        branch_why = ("P8 is better than P8c by more than "
                      f"{thr} nats. The restart helped. P8's causal claim "
                      "('more tokens made the model better') MUST BE "
                      "WITHDRAWN: the tokens alone are not the driver.")
    else:
        branch = "TOKENS_ONLY_WINS"
        branch_why = ("P8c is better than P8 by more than "
                      f"{thr} nats. The constant floor ended HIGHER. The "
                      "restart hurt, the tokens are the driver, and the "
                      "restart is a liability.")
    gate("C3", "P8 against P8c: the comparison that answers the question",
         "PASS",
         f"P8 {p8_new_h:.6f} vs P8c {c_new_h:.6f}; delta(P8-P8c) "
         f"{delta:+.6f} nats; branch {branch}",
         f"|delta| <= {thr} -> NOT_SEPARABLE; delta < -{thr} -> "
         f"SCHEDULE_ADVANTAGE; delta > {thr} -> TOKENS_ONLY_WINS",
         branch_why + "  [source: " + c3_source + "]")

    # ---------------- C4 no regression ------------------------------
    g_old = float(read["greedy"]["old"]["copy8"])
    g_new = float(read["greedy"]["new"]["copy8"])
    tk_new = float(read["topk50"]["new"]["copy8"])
    models = reversal.get("models", {})
    res: dict = {}
    for name in ("old", "new"):
        cells = (models.get(name) or {}).get("results", {})
        nl = sum(1 for c in cells.values() for p in c.get("pred", [])
                 if "\n" in p)
        tot = sum(int(c.get("n", 0)) for c in cells.values())
        task = [float(cells[c]["exact"]) for c in TASK_CELLS if c in cells]
        res[name] = {
            "newline_rate": (nl / tot) if tot else float("nan"),
            "n_predictions": tot,
            "n_task_cells": len(task),
            "task_accuracy": (sum(task) / len(task)) if task else float("nan"),
        }
    c4_ok = (g_new <= g_old + M["copy8_regression_max"]
             and tk_new <= M["copy8_topk_max"]
             and res["new"]["newline_rate"] <= M["newline_rate_max"]
             and res["new"]["task_accuracy"]
             >= res["old"]["task_accuracy"] - M["task_accuracy_drop_max"])
    gate("C4", "the control arm did not regress the model",
         "PASS" if c4_ok else "FAIL",
         f"greedy copy8 {g_old:.3f} -> {g_new:.3f}; top-k50 copy8 "
         f"{tk_new:.3f}; newline rate "
         f"{res['old']['newline_rate'] * 100:.3f}% -> "
         f"{res['new']['newline_rate'] * 100:.3f}%; task accuracy "
         f"{res['old']['task_accuracy']:.4f} -> "
         f"{res['new']['task_accuracy']:.4f}",
         f"greedy new <= old + {M['copy8_regression_max']} AND top-k50 new "
         f"<= {M['copy8_topk_max']} AND newline rate <= "
         f"{M['newline_rate_max'] * 100:.1f}% AND task accuracy new >= old - "
         f"{M['task_accuracy_drop_max']}",
         "a control that is worse than the start is still a valid control, "
         "but it says the extra tokens were actively harmful at a constant "
         "floor, which is a different claim and must be visible")

    # ---------------- THE DECISION ----------------------------------
    p8_gates = {g["id"]: g["status"] for g in p8_verdict.get("gates", [])}
    p8_seam = p8_verdict.get("headline", {}).get("seam_branch")
    p8_must = ("G0", "G1", "G3", "G4", "G5", "G6")
    p8_own_ok = all(p8_gates.get(g) == "PASS" for g in p8_must)
    c1_ok = next(g["status"] for g in gates if g["id"] == "C1") == "PASS"
    c2_ok = next(g["status"] for g in gates if g["id"] == "C2") == "PASS"

    if not c1_ok:
        decision = "INVALID"
        decision_why = ("C1 failed: the control arm is invalid, so NO "
                        "comparison is claimed. A broken control cannot "
                        "support any conclusion, including a negative one.")
    elif p8_seam == "RESTART_BUMP" and branch == "SCHEDULE_ADVANTAGE":
        decision = "WITHDRAWN"
        decision_why = ("P8's own gate G7 reported RESTART_BUMP and C3's "
                        "branch is SCHEDULE_ADVANTAGE. The sentence 'more "
                        "tokens made the model better' is removed from every "
                        "document that carries it, exactly as P6's claim was "
                        "withdrawn by P7.")
    elif not c2_ok:
        # REGISTERED ORDER, FIXED BEFORE THE DATA ARRIVED: the registration
        # says "if_C2_fails: ... the two arms disagree and the honest report
        # is that the attribution is unresolved. Say exactly that." The
        # original ordering let SUPPORTED fire on a failed C2 when the
        # branch was NOT_SEPARABLE - contradicting the contract. C2's
        # failure now blocks the reinstatement of P8's claim regardless of
        # branch, and only the direct endpoint comparison (above) can
        # withdraw it outright.
        decision = "UNRESOLVED"
        decision_why = ("C2 failed: the constant-floor continuation did not "
                        "improve the model by the registered minimum, so "
                        "P8's causal claim is NOT reinstated and the "
                        "attribution is UNRESOLVED - the two arms disagree "
                        "and this verdict says exactly that."
                        + (f" Separately, P8's own G7 reported "
                           f"{p8_seam}, so P8's claim remains withdrawn per "
                           "P8's own registration."
                           if p8_seam == "RESTART_BUMP" else ""))
    elif p8_own_ok and branch in ("NOT_SEPARABLE", "TOKENS_ONLY_WINS"):
        decision = "SUPPORTED"
        decision_why = (f"P8's own gates {', '.join(p8_must)} passed, C2 "
                        "passed and C3's branch is "
                        f"{branch}. The extra tokens are the plausible "
                        "driver and the learning-rate restart adds no "
                        "measurable advantage.")
    else:
        decision = "UNRESOLVED"
        decision_why = ("The registered branches did not select a decision: "
                        f"P8's own gates passed={p8_own_ok}, seam="
                        f"{p8_seam}, C3 branch={branch}. Say exactly that.")

    failed = [g["id"] for g in gates if g["status"] == "FAIL"]

    out = {
        "prereg": "P8C_PREREG.json",
        "headline": {
            "p8_harmonized": p8_new_h,
            "p8c_harmonized": c_new_h,
            "p8c_improvement_nats": c_improvement,
            "delta_p8_minus_p8c": delta,
            "c3_branch": branch,
            "p8_seam_branch": p8_seam,
            "p8c_prediction_band": M["prediction_band"],
            "p8c_inside_prediction_band":
                M["prediction_band"][0] <= c_new_h <= M["prediction_band"][1],
        },
        "gates": gates,
        "failed_gates": failed,
        "decision": decision,
        "decision_why": decision_why,
        "c3_source": c3_source,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print()
    print("=" * 84)
    print("P8c VERDICT")
    print("=" * 84)
    for g in gates:
        print(f"  {g['status']:4s}  {g['id']}  {g['name']}")
        print(f"          measured : {g['measured']}")
        print(f"          threshold: {g['threshold']}")
    print()
    print(f"P8  harmonized {p8_new_h:.6f}")
    print(f"P8c harmonized {c_new_h:.6f}  (improvement {c_improvement:+.6f})")
    print(f"delta(P8 - P8c) {delta:+.6f} nats   branch {branch}")
    print(f"P8's own seam branch: {p8_seam}")
    print(f"DECISION: {decision}")
    print(f"  {decision_why}")
    if not out["headline"]["p8c_inside_prediction_band"]:
        print()
        print(f"NOTE: P8c's endpoint {c_new_h:.6f} is OUTSIDE the registered "
              f"prediction band {M['prediction_band']}. The band was "
              "registered before the arm ran; this is reported, not "
              "explained away.")
    print()
    print(f"wrote {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
