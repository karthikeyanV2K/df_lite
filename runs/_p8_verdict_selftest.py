"""SELFTEST for the P8 verdict computer: it must be able to say FAIL.

    python runs/_p8_verdict_selftest.py

A gate that has never been seen to fail is unchecked. This builds three
synthetic-but-well-formed artefact sets and asserts the verdict:

  CASE 1  "the run changed nothing"   -> G1/G2/G3/G7 FAIL, verdict FAIL
  CASE 2  "a good run"                 -> every gate PASS, verdict PASS
  CASE 3  "a restart bump"             -> G7 FAIL (RESTART_BUMP), verdict FAIL

The synthetic files are written to a temp directory and the verdict
computer is run as a subprocess, so the test exercises the real entry
point rather than a look-alike.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERDICT = ROOT / "runs" / "_p8_verdict.py"
PREREG = json.loads((ROOT / "P8_PREREG.json").read_text(encoding="utf-8"))
M = PREREG["machine"]

CELLS = ([f"test_{k}_len{n}" for k in ("D", "ID") for n in range(2, 9)]
         + ["test_ctrl_copy", "test_ctrl_sort"])


def lr_of(step: int) -> float:
    """The registered schedule, computed the way the trainer computes it."""
    import math
    base = float(M["lr_base"])
    warmup = int(M["lr_warmup"])
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, int(M["target_step"]) - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


def make_read(old_h: float, new_h: float, ci_lo: float, ci_hi: float,
              c8_old: float, c8_new: float) -> dict:
    return {
        "harmonized": {"old": old_h, "new": new_h,
                       "improvement": old_h - new_h},
        "wide": {"old_mean": old_h, "new_mean": new_h,
                 "improvement": old_h - new_h,
                 "delta_new_minus_old": {"delta": new_h - old_h,
                                         "ci_lo": ci_lo, "ci_hi": ci_hi,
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
    for name, acc, nl in (("old", acc_old, nl_old), ("new", acc_new, nl_new)):
        results = {}
        for i, c in enumerate(CELLS):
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
                 post_steps: list[int]) -> dict:
    metrics = [{"step": 45000, "val_loss": float(M["pre_seam_metric_val_loss"]),
                "lr": 6e-5}]
    for s in post_steps:
        metrics.append({"step": s, "val_loss": post_val, "lr": lr_of(s)})
    return {
        "step": step,
        "final_val_loss": 3.2,
        "metrics": metrics,
        "tokenizer": {"sha256": M["tokenizer_sha256"]},
        "sha256": "0" * 64,
        "bytes": 1510374085,
        "tokens_total": step * 32768,
        "resume": {"sha256": M["craft_ckpt_sha256"], "step": 45000},
        "rng_restored": rng_restored,
        "final_step_reached": step >= int(M["target_step"]),
    }


def run_case(tmp: pathlib.Path, name: str, read: dict, reversal: dict,
             summary: dict) -> dict:
    d = tmp / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "read.json").write_text(json.dumps(read), encoding="utf-8")
    (d / "reversal.json").write_text(json.dumps(reversal), encoding="utf-8")
    (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    p = subprocess.run(
        [sys.executable, str(VERDICT),
         "--read", str(d / "read.json"),
         "--reversal", str(d / "reversal.json"),
         "--summary", str(d / "summary.json"),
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
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)

        # CASE 1: the run changed nothing.
        v1 = run_case(
            tmp, "case1",
            make_read(3.2787, 3.2787, 0.0, 0.0, 0.746, 0.746),
            make_reversal(0.50, 0.50),
            make_summary(45000, True, 3.2, []))
        s1 = statuses(v1)
        print("CASE 1  the run changed nothing")
        check(v1["verdict"] == "FAIL", "case1 verdict is FAIL")
        check(s1["G1"] == "FAIL", "case1 G1 FAIL")
        check(s1["G2"] == "FAIL", "case1 G2 FAIL")
        check(s1["G3"] == "FAIL", "case1 G3 FAIL")
        check(s1["G7"] == "FAIL", "case1 G7 FAIL (no post-seam points)")
        check(s1["G0"] == "PASS", "case1 G0 PASS")
        check(s1["G4"] == "PASS", "case1 G4 PASS")

        # CASE 2: a good run.
        v2 = run_case(
            tmp, "case2",
            make_read(3.2787, 3.0906, -0.25, -0.13, 0.746, 0.60),
            make_reversal(0.50, 0.52),
            make_summary(target, True, 3.20, post_steps))
        s2 = statuses(v2)
        print("CASE 2  a good run")
        check(v2["verdict"] == "PASS", "case2 verdict is PASS")
        for gid in ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7"):
            check(s2[gid] == "PASS", f"case2 {gid} PASS")
        check(v2["headline"]["seam_branch"] == "NO_BUMP",
              "case2 seam branch NO_BUMP")

        # CASE 3: a restart bump - the improvement is there, but the post-seam
        # trajectory rose above the pre-seam value by more than 0.02 nats.
        bump = float(M["pre_seam_metric_val_loss"]) + 0.05
        v3 = run_case(
            tmp, "case3",
            make_read(3.2787, 3.0906, -0.25, -0.13, 0.746, 0.60),
            make_reversal(0.50, 0.52),
            make_summary(target, True, bump, post_steps))
        s3 = statuses(v3)
        print("CASE 3  a restart bump")
        check(v3["verdict"] == "FAIL", "case3 verdict is FAIL")
        check(s3["G7"] == "FAIL", "case3 G7 FAIL")
        check(v3["headline"]["seam_branch"] == "RESTART_BUMP",
              "case3 seam branch RESTART_BUMP")

    print()
    print(f"{checks - fails} passed, {fails} failed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
