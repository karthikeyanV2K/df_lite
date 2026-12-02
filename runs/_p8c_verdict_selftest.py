"""SELFTEST for the P8c verdict computer: it must be able to say FAIL and
INVALID.

    python runs/_p8c_verdict_selftest.py

A gate that has never been seen to fail is unchecked. This builds five
synthetic-but-well-formed artefact sets and asserts the verdict:

  CASE 1  "the control arm is broken"  -> C1 FAIL, decision INVALID
  CASE 2  "the constant floor did not help" -> C2 FAIL, decision UNRESOLVED
  CASE 3  "the two schedules are the same" -> C3 NOT_SEPARABLE, SUPPORTED
  CASE 4  "the restart won"             -> C3 SCHEDULE_ADVANTAGE, WITHDRAWN
  CASE 5  "the constant floor won"      -> C3 TOKENS_ONLY_WINS, SUPPORTED

The synthetic files are written to a temp directory and the verdict computer
is run as a SUBPROCESS, so the test exercises the real entry point rather
than a look-alike.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERDICT = ROOT / "runs" / "_p8c_verdict.py"
PREREG = json.loads((ROOT / "P8C_PREREG.json").read_text(encoding="utf-8"))
M = PREREG["machine"]

CELLS = ([f"test_{k}_len{n}" for k in ("D", "ID") for n in range(2, 9)]
         + ["test_ctrl_copy", "test_ctrl_sort"])


def make_read(old_h: float, new_h: float, c8_old: float,
              c8_new: float) -> dict:
    return {
        "harmonized": {"old": old_h, "new": new_h,
                       "improvement": old_h - new_h},
        "wide": {"old_mean": old_h, "new_mean": new_h,
                 "improvement": old_h - new_h,
                 "delta_new_minus_old": {"delta": new_h - old_h,
                                         "ci_lo": new_h - old_h - 0.06,
                                         "ci_hi": new_h - old_h + 0.06,
                                         "n_units": 200, "n_resamples": 10000,
                                         "seed": 987654}},
        "greedy": {"old": {"copy8": c8_old, "loop_rate": 0.35},
                   "new": {"copy8": c8_new, "loop_rate": 0.35},
                   "copy8_delta_new_minus_old": {}, "loop_delta": 0.0},
        "temp1": {"old": {"copy8": 0.0}, "new": {"copy8": 0.0}},
        "topk50": {"old": {"copy8": 0.0}, "new": {"copy8": 0.0}},
        "models": {"old": {}, "new": {}},
    }


def make_reversal(acc_old: float, acc_new: float, nl_old: int = 0,
                  nl_new: int = 0) -> dict:
    out = {"models": {}}
    for name, acc, nl in (("old", acc_old, nl_new), ("new", acc_new, nl_new)):
        results = {}
        for c in CELLS:
            is_task = c not in ("test_ctrl_copy", "test_ctrl_sort")
            exact = acc if is_task else 0.5
            n = 100
            preds = ["x" * 20] * n
            if nl:
                preds[0] = "x" * 19 + "\n"
            results[c] = {"exact": exact, "n": n, "correct": int(exact * n),
                          "pred": preds}
        out["models"][name] = {"results": results}
    return out


def make_summary(step: int, rng_restored: bool, post_val: float,
                 post_steps: list[int], lr: float | None = None,
                 tokenizer_sha: str | None = None,
                 resume_sha: str | None = None) -> dict:
    lr = M["constant_lr"] if lr is None else lr
    tok = M["tokenizer_sha256"] if tokenizer_sha is None else tokenizer_sha
    res = M["craft_ckpt_sha256"] if resume_sha is None else resume_sha
    metrics = [{"step": 45000, "val_loss": 3.25, "lr": 6e-5}]
    for s in post_steps:
        metrics.append({"step": s, "val_loss": post_val, "lr": lr})
    return {
        "step": step,
        "final_val_loss": 3.2,
        "metrics": metrics,
        "tokenizer": {"sha256": tok},
        "sha256": "0" * 64,
        "bytes": 1510374085,
        "tokens_total": step * 32768,
        "resume": {"sha256": res, "step": 45000},
        "rng_restored": rng_restored,
        "final_step_reached": step >= int(M["target_step"]),
    }


def make_p8_verdict(seam: str, all_pass: bool) -> dict:
    ids = ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7")
    gates = [{"id": g,
              "status": "PASS" if (all_pass or g == "G7") else "FAIL"}
             for g in ids]
    if seam == "RESTART_BUMP":
        for g in gates:
            if g["id"] == "G7":
                g["status"] = "FAIL"
    return {"gates": gates, "headline": {"seam_branch": seam},
            "verdict": "PASS" if all_pass else "FAIL"}


def run_case(tmp: pathlib.Path, name: str, c_read: dict, c_rev: dict,
             c_summ: dict, p8_read: dict, p8_summ: dict,
             p8_verdict: dict) -> dict:
    d = tmp / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "c_read.json").write_text(json.dumps(c_read), encoding="utf-8")
    (d / "c_rev.json").write_text(json.dumps(c_rev), encoding="utf-8")
    (d / "c_summ.json").write_text(json.dumps(c_summ), encoding="utf-8")
    (d / "p8_read.json").write_text(json.dumps(p8_read), encoding="utf-8")
    (d / "p8_summ.json").write_text(json.dumps(p8_summ), encoding="utf-8")
    (d / "p8_verdict.json").write_text(json.dumps(p8_verdict),
                                        encoding="utf-8")
    p = subprocess.run(
        [sys.executable, str(VERDICT),
         "--read", str(d / "c_read.json"),
         "--reversal", str(d / "c_rev.json"),
         "--summary", str(d / "c_summ.json"),
         "--p8_read", str(d / "p8_read.json"),
         "--p8_summary", str(d / "p8_summ.json"),
         "--p8_verdict", str(d / "p8_verdict.json"),
         "--compare", str(d / "does-not-exist.json"),
         "--out", str(d / "verdict.json")],
        capture_output=True, text=True, cwd=str(ROOT))
    if p.returncode != 0:
        print(p.stdout[-3000:])
        print(p.stderr[-3000:])
        raise SystemExit(f"case {name}: verdict computer exited {p.returncode}")
    return json.loads((d / "verdict.json").read_text(encoding="utf-8"))


def statuses(v: dict) -> dict[str, str]:
    return {g["id"]: g["status"] for g in v["gates"]}


def main() -> int:
    fails = 0
    checks = 0

    def check(cond: bool, what: str) -> None:
        nonlocal fails, checks
        checks += 1
        if not cond:
            fails += 1
            print(f"  FAIL  {what}")

    target = int(M["target_step"])
    post_steps = list(range(46000, target + 1, 1000))
    old_h = float(M["old_harmonized_calibration"])

    # a healthy P8: every gate PASS, no restart bump
    p8_read_ok = make_read(old_h, 3.0906, 0.746, 0.60)
    p8_summ_ok = make_summary(target, True, 3.20, post_steps)
    p8_verdict_ok = make_p8_verdict("NO_BUMP", all_pass=True)
    # a P8 with a restart bump
    p8_verdict_bump = make_p8_verdict("RESTART_BUMP", all_pass=False)

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)

        # CASE 1: the control arm is broken (the RNG did not restore).
        # A broken control must NOT support any conclusion.
        v1 = run_case(
            tmp, "case1",
            make_read(old_h, 3.14, 0.746, 0.60),
            make_reversal(0.50, 0.52),
            make_summary(target, False, 3.20, post_steps),
            p8_read_ok, p8_summ_ok, p8_verdict_ok)
        s1 = statuses(v1)
        print("CASE 1  the control arm is broken")
        check(s1["C1"] == "FAIL", "case1 C1 FAIL")
        check(v1["decision"] == "INVALID", "case1 decision INVALID")
        check(v1["failed_gates"] == ["C1"], "case1 only C1 failed")

        # CASE 1b: the constant learning rate was NOT constant.
        v1b = run_case(
            tmp, "case1b",
            make_read(old_h, 3.14, 0.746, 0.60),
            make_reversal(0.50, 0.52),
            make_summary(target, True, 3.20, post_steps, lr=1.49e-4),
            p8_read_ok, p8_summ_ok, p8_verdict_ok)
        s1b = statuses(v1b)
        print("CASE 1b the learning rate was not constant")
        check(s1b["C1"] == "FAIL", "case1b C1 FAIL")
        check(v1b["decision"] == "INVALID", "case1b decision INVALID")

        # CASE 2: the constant floor did NOT help -> the arms disagree and
        # the attribution is UNRESOLVED, not "the schedule won".
        v2 = run_case(
            tmp, "case2",
            make_read(old_h, old_h, 0.746, 0.746),
            make_reversal(0.50, 0.50),
            make_summary(target, True, 3.20, post_steps),
            p8_read_ok, p8_summ_ok, p8_verdict_ok)
        s2 = statuses(v2)
        print("CASE 2  the constant floor did not help")
        check(s2["C2"] == "FAIL", "case2 C2 FAIL")
        check(v2["decision"] == "UNRESOLVED", "case2 decision UNRESOLVED")

        # CASE 3: the two schedules ended in the same place.
        v3 = run_case(
            tmp, "case3",
            make_read(old_h, 3.0910, 0.746, 0.60),
            make_reversal(0.50, 0.52),
            make_summary(target, True, 3.20, post_steps),
            p8_read_ok, p8_summ_ok, p8_verdict_ok)
        s3 = statuses(v3)
        print("CASE 3  the two schedules are the same")
        check(v3["headline"]["c3_branch"] == "NOT_SEPARABLE",
              "case3 branch NOT_SEPARABLE")
        check(v3["decision"] == "SUPPORTED", "case3 decision SUPPORTED")

        # CASE 3b: the endpoints are the same BUT C2 failed (the constant
        # floor did not improve the model by the registered minimum). The
        # registered rule says a failed C2 means the attribution is
        # UNRESOLVED - the claim is NOT reinstated on a same-endpoint
        # comparison alone. (The original ordering printed SUPPORTED here;
        # that was a code/contract mismatch, fixed before the real data
        # arrived.)
        v3b = run_case(
            tmp, "case3b",
            make_read(old_h, old_h - 0.001, 0.746, 0.60),
            make_reversal(0.50, 0.52),
            make_summary(target, True, 3.20, post_steps),
            make_read(old_h, old_h - 0.001, 0.746, 0.60),
            p8_summ_ok, p8_verdict_ok)
        s3b = statuses(v3b)
        print("CASE 3b same endpoints but C2 failed")
        check(v3b["headline"]["c3_branch"] == "NOT_SEPARABLE",
              "case3b branch NOT_SEPARABLE")
        check(s3b["C2"] == "FAIL", "case3b C2 FAIL")
        check(v3b["decision"] == "UNRESOLVED",
              "case3b decision UNRESOLVED (a failed C2 blocks SUPPORTED)")

        # CASE 4: the restart won -> P8's causal claim is WITHDRAWN.
        v4 = run_case(
            tmp, "case4",
            make_read(old_h, 3.2500, 0.746, 0.60),
            make_reversal(0.50, 0.52),
            make_summary(target, True, 3.20, post_steps),
            p8_read_ok, p8_summ_ok, p8_verdict_bump)
        s4 = statuses(v4)
        print("CASE 4  the restart won")
        check(v4["headline"]["c3_branch"] == "SCHEDULE_ADVANTAGE",
              "case4 branch SCHEDULE_ADVANTAGE")
        check(v4["decision"] == "WITHDRAWN", "case4 decision WITHDRAWN")

        # CASE 5: the constant floor won -> the tokens are the driver and
        # the restart is a liability.
        v5 = run_case(
            tmp, "case5",
            make_read(old_h, 3.0000, 0.746, 0.60),
            make_reversal(0.50, 0.52),
            make_summary(target, True, 3.20, post_steps),
            p8_read_ok, p8_summ_ok, p8_verdict_ok)
        print("CASE 5  the constant floor won")
        check(v5["headline"]["c3_branch"] == "TOKENS_ONLY_WINS",
              "case5 branch TOKENS_ONLY_WINS")
        check(v5["decision"] == "SUPPORTED", "case5 decision SUPPORTED")

    print()
    print(f"{checks - fails} passed, {fails} failed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
