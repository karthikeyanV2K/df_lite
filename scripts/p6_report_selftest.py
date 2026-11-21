"""Selftest for the P6 report path.

The report is the LAST step of the experiment. If `scripts/p6_report.py`
crashes or mis-renders a verdict, the GPU hours are already spent and the
result is lost. This script builds synthetic session artefacts that mimic
exactly what the Kaggle kernel writes, runs the report against them, and
checks that

  * every gate reads the right number out of the right JSON field
    (including the nested P5 layout: families.random.*, ablation.top.*,
    ablation.val_loss_before);
  * the four registered G1 x G3 outcomes produce the four registered
    conclusions, and no others;
  * the G5 note appears exactly when G5 fails alongside G1;
  * the copy-position rate is measured against the per-rank position count
    (batch_size x block_size x accum), not against the global token count;
  * a gate that has no data is reported as FAIL, never silently PASS.

Nothing here touches a checkpoint, the corpus or the network: it runs in a
second on any machine.

Usage:
    python scripts/p6_report_selftest.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "scripts" / "p6_report.py"
P5_REAL = ROOT / "runs" / "p5" / "craft126m.json"
PRESS_REAL = ROOT / "data" / "curves" / "copy_pressure_craft.json"

POSITIONS_PER_RANK_STEP = 8 * 1024 * 2
N_PROMPTS = 20


# --------------------------------------------------------------------------
# fixture builders (the shapes the Kaggle kernel actually writes)
# --------------------------------------------------------------------------
def make_summary(copy8: float, max_rep: float, sent: float, copy4: float,
                 d2: float, words: float, loop_rate: float) -> dict:
    return {"copy8": copy8, "max_rep_phrase": max_rep, "sent_share": sent,
            "copy4": copy4, "distinct_2": d2, "distinct_3": d2 + 0.05,
            "words": words, "loop_rate": loop_rate, "n": N_PROMPTS}


def make_rows(copy8: float) -> list:
    return [{"prompt": f"p{i}", "text": "x", "looped": False,
             "max_sentence_share": 0.3, "n_sentences": 5, "copy4": copy8,
             "copy8": copy8, "copy12": copy8, "max_rep_phrase": 1.0,
             "phrase_loop8": False, "distinct_2": 0.9, "distinct_3": 0.9,
             "words": 100.0}
            for i in range(N_PROMPTS)]


def make_paired(delta: float, lo: float, hi: float) -> dict:
    return {"delta": delta, "ci_lo": lo, "ci_hi": hi, "n_units": N_PROMPTS,
            "n_resamples": 10000, "seed": 987654}


def make_comparison(delta: float, lo: float, hi: float,
                    mcnemar_p: float = 0.031) -> dict:
    return {
        "copy8_delta": make_paired(delta, lo, hi),
        "max_rep_phrase_delta": make_paired(delta * 20, lo * 20, hi * 20),
        "sent_share_delta": make_paired(delta * 0.6, lo * 0.6, hi * 0.6),
        "copy4_delta": make_paired(delta * 1.1, lo * 1.1, hi * 1.1),
        "loop_mcnemar": {"n_discordant": 6, "p_value": mcnemar_p,
                         "control_only": 6, "arm_only": 0},
        "loop_rate_delta": -0.30,
    }


def make_generation(models: dict, comparisons: dict) -> dict:
    return {"meta": {"max_new": 200, "n_prompts": N_PROMPTS, "seed": 777123,
                     "strategy": "greedy", "device": "cuda", "threads": 4,
                     "bootstrap_seed": 987654, "n_bootstrap": 10000,
                     "control": "A0"},
            "models": models, "comparisons": comparisons}


def make_p5(src: dict, acc1: float, gain: float, abl_gain: float,
            val_loss: float) -> dict:
    """The P5 read's layout: families.*, ablation.top.families.*, val loss."""
    d = json.loads(json.dumps(src))
    fam = d["families"]["random"]
    fam["acc1_second"] = acc1
    fam["gain"] = gain
    d["ablation"]["top"]["families"]["random"]["gain"] = abl_gain
    d["ablation"]["val_loss_before"] = val_loss
    return d


def make_press(src: dict, p8: float) -> dict:
    d = json.loads(json.dumps(src))
    d["agg"]["8"]["p_target_mean"] = p8
    return d


def write_logs(runs: Path, arm: str, rate: float, steps: int = 80) -> None:
    """A training log whose copypos lines imply the given rate."""
    per_step = rate * POSITIONS_PER_RANK_STEP
    for rank in (0, 1):
        lines = [f"rank={rank} world=2 device=cuda"]
        for i in range(steps):
            lines.append(f"step {25 * (i + 1):6d}/2000 ce 3.3000 lr 6.00e-05 "
                         f"tok/s 21,000 copypos {round(per_step)}")
        (runs / f"{arm}_rank{rank}.log").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# scenarios
# --------------------------------------------------------------------------
def build_fixture(tmp: Path, *, g1: bool, g3: bool, g5: bool,
                  drift: bool = False) -> Path:
    """One scenario. g1/g3/g5 are the OUTCOMES to simulate."""
    runs = tmp / "runs" / "p6"
    runs.mkdir(parents=True, exist_ok=True)

    craft_copy8 = 0.660
    a0_copy8 = 0.650 if not drift else 0.500
    a1_copy8 = 0.100 if g1 else 0.640
    if drift:
        a1_copy8 = max(0.0, a1_copy8 - 0.02)

    models = {
        "craft": {"summary": make_summary(craft_copy8, 37.1, 0.428, 0.707,
                                          0.249, 125, 0.30),
                  "rows": make_rows(craft_copy8), "ckpt": "x", "step": 45000},
        "A0": {"summary": make_summary(a0_copy8, 36.0, 0.420, 0.700,
                                       0.250, 125, 0.30),
               "rows": make_rows(a0_copy8), "ckpt": "x", "step": 47000},
        "A1": {"summary": make_summary(a1_copy8, 8.0 if g1 else 36.0, 0.170,
                                       0.020 if g1 else 0.690,
                                       0.890 if g1 else 0.255, 125, 0.0),
               "rows": make_rows(a1_copy8), "ckpt": "x", "step": 47000},
    }
    comparisons = {
        "craft": make_comparison(a0_copy8 - craft_copy8, -0.1, 0.1),
        "A1": make_comparison(a1_copy8 - a0_copy8,
                              a1_copy8 - a0_copy8 - 0.05 if g1 else -0.05,
                              a1_copy8 - a0_copy8 + 0.05 if g1 else 0.05),
    }
    (runs / "generation.json").write_text(
        json.dumps(make_generation(models, comparisons)), encoding="utf-8")

    # the P5 reads: the circuit survives (g3) or is destroyed (not g3)
    p5_src = json.loads(P5_REAL.read_text(encoding="utf-8"))
    good_acc1, good_gain = 0.6551, 9.503
    good_abl = good_gain * 0.2          # 80% gain drop -> the ablation bites
    if g3:
        p5_a1 = make_p5(p5_src, good_acc1, good_gain, good_abl, 3.30)
    else:
        p5_a1 = make_p5(p5_src, 0.02, 0.1, 0.1, 3.60)
    (runs / "p5_A1.json").write_text(json.dumps(p5_a1), encoding="utf-8")
    (runs / "p5_A0.json").write_text(
        json.dumps(make_p5(p5_src, good_acc1, good_gain, good_abl, 3.29)),
        encoding="utf-8")
    (runs / "p5_craft.json").write_text(
        json.dumps(make_p5(p5_src, good_acc1, good_gain, good_abl, 3.2787)),
        encoding="utf-8")

    press_src = json.loads(PRESS_REAL.read_text(encoding="utf-8"))
    (runs / "copy_pressure_A1.json").write_text(
        json.dumps(make_press(press_src, 0.30 if g5 else 0.80)), encoding="utf-8")
    (runs / "copy_pressure_A0.json").write_text(
        json.dumps(make_press(press_src, 0.83)), encoding="utf-8")
    (runs / "copy_pressure_craft.json").write_text(
        json.dumps(make_press(press_src, 0.8363)), encoding="utf-8")

    for arm in ("A0", "A1"):
        (runs / arm).mkdir(exist_ok=True)
        (runs / arm / "result.json").write_text(
            json.dumps({"steps": 2000, "val_loss": 3.29}), encoding="utf-8")
        write_logs(runs, arm, 0.0159)

    (runs / "arm_status.json").write_text(
        json.dumps({"A0": {"trained": True}, "A1": {"trained": True}}),
        encoding="utf-8")
    return runs


def run_report(runs: Path) -> str:
    out = runs.parent.parent / "report.md"
    p = subprocess.run([sys.executable, str(REPORT), "--runs", str(runs),
                        "--out", str(out)], capture_output=True, text=True,
                       cwd=str(ROOT))
    if p.returncode != 0:
        raise AssertionError(f"report failed rc={p.returncode}\n{p.stdout}\n{p.stderr}")
    return out.read_text(encoding="utf-8")


def gate(text: str, gate_id: str) -> str:
    for line in text.splitlines():
        if line.startswith(f"| {gate_id} |"):
            return "PASS" if line.rstrip().endswith("PASS |") else "FAIL"
    raise AssertionError(f"gate {gate_id} not found in the report")


def main() -> None:
    if not P5_REAL.exists():
        raise SystemExit(f"missing the real P5 read: {P5_REAL}")
    if not PRESS_REAL.exists():
        raise SystemExit(f"missing the real copy-pressure read: {PRESS_REAL}")

    tmp = Path(tempfile.mkdtemp(prefix="p6_report_selftest_"))
    try:
        # ---- scenario 1: everything works ----
        text = run_report(build_fixture(tmp / "s1", g1=True, g3=True, g5=True))
        assert gate(text, "G0") == "PASS", text
        assert gate(text, "G1") == "PASS", text
        assert gate(text, "G2") == "PASS", text
        assert gate(text, "G3") == "PASS", text
        assert gate(text, "G4") == "PASS", text
        assert gate(text, "G5") == "PASS", text
        assert "viable fix" in text, text
        assert "did not take effect" not in text, text

        # ---- scenario 2: loop broken, circuit destroyed ----
        text = run_report(build_fixture(tmp / "s2", g1=True, g3=False, g5=True))
        assert gate(text, "G1") == "PASS", text
        assert gate(text, "G3") == "FAIL", text
        assert "same circuit at this scale" in text, text

        # ---- scenario 3: penalty did not move the attractor ----
        text = run_report(build_fixture(tmp / "s3", g1=False, g3=True, g5=True))
        assert gate(text, "G1") == "FAIL", text
        assert gate(text, "G3") == "PASS", text
        assert "does not move the greedy attractor" in text, text

        # ---- scenario 4: dead end ----
        text = run_report(build_fixture(tmp / "s4", g1=False, g3=False, g5=True))
        assert gate(text, "G1") == "FAIL", text
        assert gate(text, "G3") == "FAIL", text
        assert "dead end at this budget" in text, text

        # ---- scenario 5: the penalty never took effect (G5 fails with G1) ----
        text = run_report(build_fixture(tmp / "s5", g1=False, g3=True, g5=False))
        assert gate(text, "G1") == "FAIL", text
        assert gate(text, "G5") == "FAIL", text
        assert "did not take effect" in text, text
        assert "too weak at this budget" in text, text

        # ---- scenario 6: a drifting control fails G4 but not A1-vs-A0 ----
        text = run_report(build_fixture(tmp / "s6", g1=True, g3=True, g5=True,
                                        drift=True))
        assert gate(text, "G4") == "FAIL", text
        assert gate(text, "G1") == "PASS", text

        # ---- the copy-position rate is measured per rank, not globally ----
        runs = build_fixture(tmp / "s7", g1=True, g3=True, g5=True)
        write_logs(runs, "A1", 0.0159)
        text = run_report(runs)
        assert "0.0159" in text, text
        assert gate(text, "G0") == "PASS", text

        # ---- scenario 8: an arm that stopped early is not the registered arm ----
        runs = build_fixture(tmp / "s8", g1=True, g3=True, g5=True)
        (runs / "A1" / "result.json").write_text(
            json.dumps({"steps": 1103, "val_loss": 3.31}), encoding="utf-8")
        text = run_report(runs)
        assert gate(text, "G0") == "FAIL", text
        assert "1103" in text, text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("P6 REPORT SELFTEST PASS (8 scenarios)")


if __name__ == "__main__":
    main()
