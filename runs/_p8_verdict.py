"""COMPUTE P8's verdict from the artefacts. The verdict is code, not narrative.

    python runs/_p8_verdict.py

Reads (all produced by the kernel, all small):
    runs/p8/read.json           scripts/p8_read.py's output
    runs/p8/reversal_read.json  eval/p3_eval.py's output
    runs/p8/ckpt_summary.json   the notebook's compact checkpoint summary

Reads the thresholds from P8_PREREG.json's "machine" block, so the verdict
cannot drift from the registration. Writes runs/p8_verdict.json and prints
one table.

WHY THE VERDICT IS COMPUTED AND NOT WRITTEN
-------------------------------------------
A verdict written by hand is a story about the numbers; a verdict computed
by code is a function of the numbers. The branches that were registered
before the arms ran are implemented here, so "G7 said RESTART_BUMP" is a
fact about the trajectory rather than a recollection.

A FAILED RUN'S NUMBER MAY APPEAR ONLY INSIDE A ROW MARKED AS A FAILED GATE
(the same rule P6's renderer follows).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

# The trainer's own schedule function: the gate checks the lr the run
# actually logged against the lr the registration says it must have used.
from pretrain import get_lr  # noqa: E402

PREREG = ROOT / "P8_PREREG.json"
READ = ROOT / "runs" / "p8" / "read.json"
REVERSAL = ROOT / "runs" / "p8" / "reversal_read.json"
SUMMARY = ROOT / "runs" / "p8" / "ckpt_summary.json"
OUT = ROOT / "runs" / "p8_verdict.json"

TASK_CELLS = tuple(
    f"test_{kind}_len{n}" for kind in ("D", "ID") for n in range(2, 9))
ALL_CELLS = TASK_CELLS + ("test_ctrl_copy", "test_ctrl_sort")


def need(path: pathlib.Path) -> dict:
    if not path.exists():
        print(f"MISSING {path}")
        print("The kernel has not produced this artefact yet, so there is no "
              "verdict to compute. Run the P8 kernel first "
              "(P8_RUNBOOK.md).")
        raise SystemExit(2)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", default=str(READ))
    ap.add_argument("--reversal", default=str(REVERSAL))
    ap.add_argument("--summary", default=str(SUMMARY))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    read_p = pathlib.Path(args.read)
    reversal_p = pathlib.Path(args.reversal)
    summary_p = pathlib.Path(args.summary)
    out_p = pathlib.Path(args.out)

    prereg = need(PREREG)
    M = prereg["machine"]
    read = need(read_p)
    reversal = need(reversal_p)
    summ = need(summary_p)

    gates: list[dict] = []

    def gate(gid, name, status, measured, threshold, why=""):
        gates.append({"id": gid, "name": name, "status": status,
                      "measured": measured, "threshold": threshold,
                      "why": why})

    # ---------------- G0 estimator calibration ----------------
    old_h = float(read["harmonized"]["old"])
    new_h = float(read["harmonized"]["new"])
    improvement = float(read["harmonized"]["improvement"])
    calib = abs(old_h - M["old_harmonized_calibration"])
    gate("G0", "estimator calibration",
         "PASS" if calib <= M["old_harmonized_tolerance"] else "FAIL",
         f"|old {old_h:.6f} - P4 {M['old_harmonized_calibration']}| = {calib:.6f}",
         f"<= {M['old_harmonized_tolerance']}",
         "if the estimator has drifted, every other gate is meaningless")

    # ---------------- G1 the extra tokens helped ----------------
    gate("G1", "the extra tokens helped",
         "PASS" if improvement >= M["improvement_min"] else "FAIL",
         f"improvement {improvement:+.6f} nats "
         f"({old_h:.6f} -> {new_h:.6f})",
         f">= {M['improvement_min']}",
         "the point prediction is 0.1881 nats")

    # ---------------- G2 the gain has the predicted size --------
    lo, hi = M["improvement_band"]
    gate("G2", "the gain has the predicted size",
         "PASS" if lo <= improvement <= hi else "FAIL",
         f"improvement {improvement:+.6f} nats",
         f"{lo} <= improvement <= {hi}",
         "outside the band the curve did not predict the run")

    # ---------------- G3 the gain generalises -------------------
    d = read["wide"]["delta_new_minus_old"]
    gate("G3", "the gain generalises off the 20 fixed windows",
         "PASS" if float(d["ci_hi"]) < M["wide_ci_hi_max"] else "FAIL",
         f"delta(new-old) {float(d['delta']):+.6f} "
         f"[{float(d['ci_lo']):+.6f}, {float(d['ci_hi']):+.6f}] over "
         f"{d['n_units']} windows",
         f"ci_hi < {M['wide_ci_hi_max']}",
         "the 20-window estimator is deterministic but narrow")

    # ---------------- G4 generation does not regress -------------
    g_old = float(read["greedy"]["old"]["copy8"])
    g_new = float(read["greedy"]["new"]["copy8"])
    tk_new = float(read["topk50"]["new"]["copy8"])
    t1_new = float(read["temp1"]["new"]["copy8"])
    g_ok = g_new <= g_old + M["copy8_regression_max"]
    t_ok = tk_new <= M["copy8_topk_max"]
    gate("G4", "generation does not regress",
         "PASS" if (g_ok and t_ok) else "FAIL",
         f"greedy copy8 {g_old:.3f} -> {g_new:.3f}; temp1 copy8 {t1_new:.3f}; "
         f"top-k50 copy8 {tk_new:.3f}",
         f"greedy new <= old + {M['copy8_regression_max']} AND "
         f"top-k50 new <= {M['copy8_topk_max']}",
         "a better loss can still come with worse generations")

    # ---------------- G5 the frozen behavioural read -------------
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
    g5_ok = (res["new"]["newline_rate"] <= M["newline_rate_max"]
             and res["new"]["task_accuracy"]
             >= res["old"]["task_accuracy"] - M["task_accuracy_drop_max"])
    gate("G5", "the frozen behavioural read does not regress",
         "PASS" if g5_ok else "FAIL",
         f"newline rate {res['old']['newline_rate'] * 100:.3f}% -> "
         f"{res['new']['newline_rate'] * 100:.3f}%; task accuracy "
         f"{res['old']['task_accuracy']:.4f} -> {res['new']['task_accuracy']:.4f} "
         f"({res['new']['n_task_cells']} cells, "
         f"{res['new']['n_predictions']} predictions)",
         f"newline rate <= {M['newline_rate_max'] * 100:.1f}% AND task accuracy "
         f"new >= old - {M['task_accuracy_drop_max']}",
         "P4's V4 gate was 0/3200 newlines (0.000%)")

    # ---------------- G6 run integrity ---------------------------
    metrics = summ.get("metrics") or []
    post = [m for m in metrics if int(m["step"]) > 45000]
    vals = [float(m["val_loss"]) for m in metrics]
    tok_sha = ((summ.get("tokenizer") or {}).get("sha256"))
    checks = {
        "final_step": int(summ.get("step", -1)) == int(M["target_step"]),
        "all_val_loss_finite": all(math.isfinite(v) for v in vals),
        "tokenizer_sha": tok_sha == M["tokenizer_sha256"],
        "rng_restored": summ.get("rng_restored") is True,
        "tokens_total": int(summ.get("tokens_total", -1)) == int(M["tokens_total"]),
        "resume_sha": ((summ.get("resume") or {}).get("sha256")
                       == M["craft_ckpt_sha256"]),
    }
    gate("G6", "run integrity",
         "PASS" if all(checks.values()) else "FAIL",
         "; ".join(f"{k}={'ok' if v else 'BAD'}" for k, v in checks.items()),
         "all six checks true",
         "a checkpoint that exists is not a checkpoint that is good")

    # ---------------- G7 the seam diagnostic ----------------------
    pre = float(M["pre_seam_metric_val_loss"])
    max_post = max((float(m["val_loss"]) for m in post), default=float("nan"))
    if not post:
        branch, why = "NO_POST_SEAM_POINTS", "the run produced no post-seam eval"
    elif max_post <= pre:
        branch = "NO_BUMP"
        why = ("the improvement is consistent with a pure token effect; no "
               "schedule artefact is visible")
    elif max_post <= pre + M["seam_bump_threshold"]:
        branch = "MILD_BUMP"
        why = "mixed; both readings are reported and no mechanism is claimed"
    else:
        branch = "RESTART_BUMP"
        why = ("the gain is a SCHEDULE effect (the 2.493x LR restart plus the "
               "re-anneal); the claim 'more tokens helped' must be withdrawn "
               "until a constant-floor control arm is run")
    lr_bad = []
    for m in post:
        want = get_lr(int(m["step"]), int(M["target_step"]),
                      float(M["lr_base"]), int(M["lr_warmup"]))
        got = float(m.get("lr", 0.0))
        if want <= 0 or abs(got - want) > M["lr_rel_tol"] * abs(want):
            lr_bad.append({"step": int(m["step"]), "logged": got, "want": want})
    g7_ok = (branch in ("NO_BUMP", "MILD_BUMP")) and not lr_bad
    gate("G7", "seam diagnostic (registered branch)",
         "PASS" if g7_ok else "FAIL",
         f"branch {branch}; pre-seam {pre:.6f}, max post-seam {max_post:.6f}, "
         f"{len(post)} post-seam evals; lr mismatches {len(lr_bad)}",
         "branch in {NO_BUMP, MILD_BUMP} and zero lr mismatches",
         why)
    if lr_bad:
        gate("G7lr", "the logged learning rate is the registered schedule",
             "FAIL", json.dumps(lr_bad[:5]), "zero mismatches",
             "a mismatch means the schedule is not the registered one")

    # ---------------- G8 not run by design -----------------------
    gate("G8", "capacity gap at 2.0B tokens", "NOT_RUN",
         "the 44M base continuation is registered as P9, not P8",
         "no verdict claimed",
         "the 1.47B-token gap (0.2553 nats) remains the only measured one")

    # G7 is a MUST-PASS gate: if the post-seam trajectory shows a restart
    # bump, the causal claim "more tokens made the model better" cannot be
    # made, and the verdict must not be a plain PASS. (The self-test in
    # runs/_p8_verdict_selftest.py caught this: G7 was computed but not
    # counted.)
    must = [g for g in gates if g["status"] in ("PASS", "FAIL")
            and g["id"] in ("G0", "G1", "G3", "G4", "G5", "G6", "G7")]
    failed = [g["id"] for g in must if g["status"] == "FAIL"]

    verdict = {
        "prereg": "P8_PREREG.json",
        "artefacts": {
            "read": str(READ.relative_to(ROOT)),
            "reversal_read": str(REVERSAL.relative_to(ROOT)),
            "ckpt_summary": str(SUMMARY.relative_to(ROOT)),
        },
        "headline": {
            "old_harmonized_val_loss": old_h,
            "new_harmonized_val_loss": new_h,
            "improvement_nats": improvement,
            "predicted_improvement_nats": M["predicted_improvement"],
            "predicted_harmonized_new": M["predicted_harmonized_new"],
            "wide_delta_new_minus_old": d,
            "seam_branch": branch,
        },
        "gates": gates,
        "failed_gates": failed,
        "verdict": ("PASS" if not failed else "FAIL"),
        "verdict_meaning": {
            "PASS": "the continuation made the model better on the registered "
                    "estimator, the gain generalised off the 20 fixed windows, "
                    "nothing regressed, and the post-seam trajectory shows no "
                    "restart bump.",
            "FAIL": "at least one registered gate failed. The failed gate's "
                    "row is the finding; the numbers above it are the "
                    "measurements that led to it.",
            "FAIL_with_G7": "the model got better, but the post-seam trajectory "
                            "shows a restart bump: the gain cannot be "
                            "attributed to the extra tokens alone. The claim "
                            "must be withdrawn until a constant-floor control "
                            "arm is run.",
        },
    }
    OUT.write_text(json.dumps(verdict, indent=2), encoding="utf-8") if out_p == OUT \
        else out_p.write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    print("=" * 84)
    print("P8 VERDICT")
    print("=" * 84)
    for g in gates:
        print(f"{g['id']:<5} {g['status']:<8} {g['name']}")
        print(f"      measured : {g['measured']}")
        print(f"      threshold: {g['threshold']}")
        if g["why"]:
            print(f"      note     : {g['why']}")
    print()
    print(f"improvement {improvement:+.6f} nats "
          f"(prediction {M['predicted_improvement']:+.4f})")
    print(f"seam branch: {branch}")
    print(f"VERDICT: {verdict['verdict']}"
          + (f"  failed: {', '.join(failed)}" if failed else ""))
    if failed == ["G7"] and branch == "RESTART_BUMP":
        print("NOTE: the model improved, but the restart bump means the gain "
              "cannot be attributed to the extra tokens alone. The claim must "
              "be withdrawn until a constant-floor control arm is run.")
        print()
        print("MEASUREMENT NOTE ON G7 (disclosure, NOT a change to the "
              "registered rule):")
        print("  G7 compares the trainer's own eval series against the "
              "pre-seam value at step 45,000.")
        print("  That eval is a RANDOM 160-window estimate: "
              "train/pretrain.py's val_loss()")
        print("  draws fresh val windows from the training RNG every time it "
              "is called, so")
        print("  two evaluations of the SAME model differ. Measured on the "
              "two published")
        print("  checkpoints (runs/p8_prereg_inputs.json):")
        print("    craft126m  metrics@45000 3.247622 vs final_val_loss "
              "3.294689  -> 0.047068 nats")
        print("    base44m    metrics@45000 3.552360 vs final_val_loss "
              "3.515705  -> 0.036651 nats")
        print("  and the craft trajectory's residual sd around its own fitted "
              "line is")
        print("  0.024166 nats. The registered G7 threshold is 0.02 nats, "
              "which is BELOW")
        print("  the instrument's own repeatability.")
        print("  So a RESTART_BUMP branch is consistent with a real warm-restart "
              "bump AND")
        print("  with sampling noise, and this verdict cannot separate them. "
              "Either way the")
        print("  registered consequence stands: the causal claim needs a "
              "constant-floor")
        print("  control arm. The PRIMARY estimator is unaffected - it is "
              "P4's harmonized")
        print("  estimator on 20 FIXED windows (seed 12345), which is "
              "deterministic.")
    print(f"wrote {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
