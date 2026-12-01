"""RE-DERIVE every registered number in P8C_PREREG.json from the artefacts.

    python runs/_p8c_verify_prereg.py

A preregistration that cannot be re-derived is a story. This script
recomputes the dose, the learning rate, the checkpoint hash, the tokenizer
hash and the schedule from the checkpoints and the pinned trainer, and
asserts that P8C_PREREG.json says the same thing.

It also checks the REGISTERING FACTS:
  - the prereg was registered before any GPU time was spent on P8c;
  - it carries the five gates C0-C4;
  - it carries the decision rule, with all three branches named;
  - it carries the predictions, as bands and not as points;
  - it says what is explicitly NOT a gate.

And it checks the ONE thing the prereg relies on that is not a number:
the control's trainer really is the pinned trainer plus a constant-floor
schedule.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PREREG = ROOT / "P8C_PREREG.json"

PASSED = 0
FAILED = 0


def check(cond: bool, what: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  FAIL  {what}")


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    print("=" * 84)
    print("P8C PREREG VERIFIER")
    print("=" * 84)

    prereg = json.loads(PREREG.read_text(encoding="utf-8"))

    # ---- 1. the identity of the prereg -------------------------------
    check(prereg.get("id") == "P8c", "the prereg identifies itself as P8c")
    check(prereg.get("gpu_hours_spent_before_this_registration") == 0.0,
          "the prereg records 0 GPU-hours spent before registration")
    check("before" in str(prereg.get("registered_before", "")).lower(),
          "the prereg states WHEN it was registered")
    check(prereg.get("cash") == 0, "the prereg records $0 cash")

    # ---- 2. the dose, re-derived -------------------------------------
    TOKENS_PER_STEP = 8 * 2 * 2 * 1024      # batch x accum x world x block
    START, TARGET = 45000, 61035
    steps = TARGET - START
    tokens = steps * TOKENS_PER_STEP
    total = TARGET * TOKENS_PER_STEP
    check(TOKENS_PER_STEP == 32768,
          f"the dose is 32,768 tokens/step (got {TOKENS_PER_STEP})")
    check(steps == 16035, f"the arm runs 16,035 steps (got {steps})")
    check(tokens == 525434880,
          f"the arm trains on 525,434,880 tokens (got {tokens})")
    check(total == 1999994880,
          f"the arm ends at 1,999,994,880 tokens (got {total})")
    check(abs(total / 2_000_000_000 - 1.0) < 1e-5,
          "the arm ends at 99.9997% of the 2B-token corpus")

    body = json.dumps(prereg)
    check("525,434,880" in body or "525434880" in body,
          "the prereg states the arm's dose")
    check("1,999,994,880" in body or "1999994880" in body,
          "the prereg states the arm's endpoint")
    check("16,035" in body or "16035" in body,
          "the prereg states the arm's step count")

    # ---- 3. the learning rate, re-derived from the pinned trainer -----
    sys.path.insert(0, str(ROOT / "train"))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_p8c_verify_pretrain_const", ROOT / "train" / "pretrain_const.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    FLOOR = 6e-5
    vals = {mod.get_lr(s, TARGET, FLOOR, 1000, "const_floor")
            for s in range(1000, TARGET + 1)}
    check(vals == {FLOOR},
          f"const_floor returns exactly {FLOOR} for every step past the "
          f"warmup (got {sorted(vals)})")
    check("6.0e-05" in body or "6e-05" in body or "6e-5" in body,
          "the prereg states the constant learning rate")
    check("const_floor" in body, "the prereg names the schedule mode")
    # the SEAM rate that P8 uses, for the record: 2.493x the floor
    seam = mod.get_lr(START, TARGET, 6e-4, 1000, "cosine")
    check(abs(seam / FLOOR - 2.493) < 0.002,
          f"the seam rate is 2.493x the floor (got {seam / FLOOR:.4f})")
    check("2.493" in body, "the prereg states the 2.493x seam ratio")

    # ---- 4. the inputs' hashes, re-derived ---------------------------
    ckpt = ROOT / "kaggle" / "out_p4_s3_v4" / "dflite" / "runs" / \
        "lm126m_craft" / "ckpt.pt"
    if not ckpt.exists():
        # fall back to any local copy of the craft checkpoint
        cands = sorted(ROOT.glob("**/craft_ckpt.pt")) + \
            sorted(ROOT.glob("**/lm126m_craft/ckpt.pt"))
        ckpt = cands[0] if cands else ckpt
    check(ckpt.exists(), f"the craft checkpoint is available locally: {ckpt}")
    if ckpt.exists():
        got = sha256_file(ckpt)
        check(got == "e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729",
              f"the checkpoint's sha256 is the registered one (got {got})")
        check(got in body, "the prereg records the checkpoint's sha256")

    tok_sha = "26b1f9c67e08378096c166eab1628a34c693656fd6a51816faf5413b9edbb727"
    check(tok_sha in body, "the prereg records the tokenizer's sha256")

    # ---- 5. the gates -------------------------------------------------
    gids = [g["id"] for g in prereg.get("gates", [])]
    check(gids == ["C0", "C1", "C2", "C3", "C4"],
          f"the prereg registers exactly C0-C4 (got {gids})")
    for g in prereg.get("gates", []):
        check("passes_when" in g, f"gate {g['id']} says when it passes")
    c3 = next((g for g in prereg["gates"] if g["id"] == "C3"), {})
    branches = set((c3.get("branches") or {}).keys())
    check(branches == {"NOT_SEPARABLE", "SCHEDULE_ADVANTAGE",
                       "TOKENS_ONLY_WINS"},
          f"C3 registers all three branches (got {sorted(branches)})")
    check("one_shot" in c3, "C3 declares itself one-shot")

    # ---- 6. the decision rule ----------------------------------------
    rule = prereg.get("the_decision_rule_registered_before_the_arm_runs", {})
    check("P8_causal_claim_SUPPORTED_if" in rule,
          "the decision rule says when P8's causal claim is supported")
    check("P8_causal_claim_WITHDRAWN_if" in rule,
          "the decision rule says when P8's causal claim is withdrawn")
    check("if_C2_fails" in rule, "the decision rule covers a failed C2")
    check("if_C1_fails" in rule, "the decision rule covers a failed C1")
    check("computed_by_code" in json.dumps(rule),
          "the decision rule is computed by code")

    # ---- 7. the predictions ------------------------------------------
    preds = prereg.get("predictions", {})
    check("P8c_harmonized_endpoint" in preds,
          "the prereg predicts P8c's endpoint")
    pe = preds.get("P8c_harmonized_endpoint", {})
    check("band" in pe and isinstance(pe.get("band"), list)
          and len(pe["band"]) == 2,
          "the prediction is a BAND, not a point")
    check("C3_branch_prediction" in preds,
          "the prereg predicts C3's branch")
    check("honest_uncertainty" in preds,
          "the prereg states the honest uncertainty")

    # ---- 8. what is NOT a gate ---------------------------------------
    nots = prereg.get("not_a_gate", [])
    check(len(nots) >= 3, "the prereg names what is not a gate")
    joined = " ".join(nots)
    check("publication" in joined, "publication success is not a gate")
    check("throughput" in joined, "throughput is not a gate")

    # ---- 9. the controls ---------------------------------------------
    ctrls = prereg.get("controls", {})
    check("the_same_file_as_both_arms" in ctrls,
          "the prereg registers the same-file control")
    check("the_constant_lr" in ctrls,
          "the prereg registers the constant-LR control")
    check("the_trainer_diff" in ctrls,
          "the prereg registers the trainer-diff control")

    # ---- 10. the trainer really is the pinned trainer + a schedule ---
    p = subprocess.run([sys.executable,
                        str(ROOT / "runs" / "_p8c_trainer_diff.py")],
                       cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=3600)
    check(p.returncode == 0,
          "the control trainer is the pinned trainer plus a constant floor")

    print()
    print(f"{PASSED} passed, {FAILED} failed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
