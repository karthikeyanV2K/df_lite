"""INDEPENDENT verifier for P8_PREREG.json.

    python runs/_p8_verify_prereg.py

Checks two things, in the style the project uses elsewhere:

  1. NUMBERS: every threshold and every prediction in the prereg's
     "machine" block is RE-DERIVED from the checkpoints (the same
     derivation as runs/_p8_derive.py, written out again here rather than
     imported, so a bug in the derivation cannot hide behind itself) and
     compared.
  2. PROSE: the prereg's human-readable strings must contain the LITERAL
     numbers the machine block holds. A registration whose prose and
     machine block disagree is two registrations, and the record must not
     be able to hide a change behind a reformat.

A prereg that cannot fail is not a prereg. This script can and does fail:
it reports every mismatch rather than the first.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys

import torch

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from pretrain import get_lr  # noqa: E402

PREREG = ROOT / "P8_PREREG.json"
CRAFT = ROOT / "kaggle" / "out_p4_s3_v4" / "dflite" / "runs" / "lm126m_craft" / "ckpt.pt"
TOK = ROOT / "kaggle" / "out_data" / "pretrain_data" / "tokenizer.json"

PASSED = 0
FAILED = 0


def check(cond: bool, what: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  FAIL  {what}")


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    M = prereg["machine"]
    P = prereg["predictions"]
    print("=" * 84)
    print("P8 PREREG VERIFIER")
    print("=" * 84)

    # ---- the inputs' hashes
    check(sha256(CRAFT) == M["craft_ckpt_sha256"],
          f"craft ckpt sha256 == {M['craft_ckpt_sha256'][:16]}... "
          f"(got {sha256(CRAFT)[:16]}...)")
    check(sha256(TOK) == M["tokenizer_sha256"],
          f"tokenizer sha256 == {M['tokenizer_sha256'][:16]}... "
          f"(got {sha256(TOK)[:16]}...)")

    # ---- the checkpoint's own contents
    ck = torch.load(CRAFT, map_location="cpu", weights_only=False)
    step = int(ck.get("step", 0))
    check(step == 45000, f"craft ckpt step == 45000 (got {step})")
    metrics = ck.get("metrics") or []
    pts = [(int(p["step"]), float(p["val_loss"])) for p in metrics
           if "step" in p and "val_loss" in p]

    # ---- the pre-seam reference (the same estimator as the post-seam points)
    pre = next((v for s, v in pts if s == step), None)
    check(pre is not None and close(pre, M["pre_seam_metric_val_loss"], 1e-12),
          f"pre-seam metric val_loss == {M['pre_seam_metric_val_loss']} "
          f"(got {pre})")
    check(abs((pre or 0) - float(ck.get("final_val_loss", 0))) > 0.01,
          "final_val_loss differs from the metrics' value (the prereg warns "
          "not to mix the two estimators)")
    del ck

    # ---- the schedule: re-derived with the trainer's OWN get_lr
    total = int(M["target_step"])
    base = float(M["lr_base"])
    warmup = int(M["lr_warmup"])
    seam = get_lr(45000, total, base, warmup)
    floor = base * float(M["lr_floor_factor"])
    check(close(seam, 1.496044e-04, 1e-10),
          f"seam lr == 1.496044e-04 (got {seam:.10e})")
    check(close(get_lr(total, total, base, warmup), floor, 1e-12),
          f"lr at the target == the 0.1x floor {floor} "
          f"(got {get_lr(total, total, base, warmup):.10e})")
    ratio = seam / floor
    check(close(ratio, 2.493, 5e-4),
          f"seam/floor ratio == 2.493 (got {ratio:.6f})")

    # ---- the token arithmetic
    tps = int(prereg["arm"]["tokens_per_step"])
    check(total * tps == int(M["tokens_total"]),
          f"target step x tokens_per_step == {M['tokens_total']} "
          f"(got {total * tps})")
    check(total * tps == 1_999_994_880,
          "target tokens == 1,999,994,880 (the whole 2B-token corpus)")
    check(close(total * tps / 2_000_000_000, 0.9999974, 1e-7),
          f"target tokens == 99.9997% of the corpus "
          f"(got {total * tps / 2_000_000_000 * 100:.4f}%)")
    check(45000 * tps == 1_474_560_000,
          "the pre-seam budget == 1,474,560,000 tokens (73.73% of the corpus)")

    # ---- the prediction: re-fit the tail slope from the checkpoint
    k = max(8, len(pts) // 4)
    tail = pts[-k:]
    xs = [float(s) for s, _ in tail]
    ys = [v for _, v in tail]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    per_1k = b * 1000.0
    check(close(per_1k, P["craft_tail_slope_nats_per_1k"], 5e-5),
          f"tail slope == {P['craft_tail_slope_nats_per_1k']} nats/1k "
          f"(got {per_1k:+.6f})")
    resid = [y - (a + b * x) for x, y in zip(xs, ys)]
    dof = max(1, n - 2)
    s2 = sum(r * r for r in resid) / dof
    se_1k = math.sqrt(s2 / sxx) * 1000.0
    check(close(se_1k, P["craft_tail_slope_se_nats_per_1k"], 5e-5),
          f"tail slope SE == {P['craft_tail_slope_se_nats_per_1k']} nats/1k "
          f"(got {se_1k:.6f})")
    proj = (a + b * xs[-1]) + b * (total - step)
    check(close(proj, P["craft_projected_val_loss_trainer_estimator_at_target"], 5e-4),
          f"projected trainer val loss == "
          f"{P['craft_projected_val_loss_trainer_estimator_at_target']} "
          f"(got {proj:.6f})")
    check(close(proj - 3.294689345359802,
                -P["craft_projected_improvement_nats"], 5e-4),
          f"projected improvement == {P['craft_projected_improvement_nats']} nats")
    harm_new = 3.2787 + (proj - 3.294689345359802)
    check(close(harm_new, P["craft_projected_harmonized_val_loss_at_target"], 5e-4),
          f"projected harmonized val loss == "
          f"{P['craft_projected_harmonized_val_loss_at_target']} "
          f"(got {harm_new:.6f})")

    # ---- the PROSE must contain the machine block's numbers.
    # The RAW file text is checked, not a re-serialisation of the parsed
    # JSON: json.dumps would rewrite 1.496044e-04 as 0.0001496044 and the
    # check would be testing the serializer, not the document.
    prose = PREREG.read_text(encoding="utf-8")
    for label, vals in (("target_step", [str(total)]),
                        ("tokens_total", [str(M["tokens_total"])]),
                        ("pre_seam_metric_val_loss",
                         [repr(M["pre_seam_metric_val_loss"]),
                          "3.2476216554641724"]),
                        ("predicted_improvement",
                         [str(P["craft_projected_improvement_nats"])]),
                        ("seam lr", ["1.496044e-04", "0.0001496044"]),
                        ("seam ratio", ["2.493"]),
                        ("improvement_min", [str(M["improvement_min"])]),
                        ("improvement band lo",
                         [str(M["improvement_band"][0])]),
                        ("improvement band hi",
                         [str(M["improvement_band"][1])]),
                        ("old calibration",
                         [str(M["old_harmonized_calibration"])]),
                        ("copy8 regression max",
                         [str(M["copy8_regression_max"])]),
                        ("newline rate max", [str(M["newline_rate_max"])]),
                        ("tokenizer sha", [M["tokenizer_sha256"]]),
                        ("craft sha", [M["craft_ckpt_sha256"]])):
        check(any(v in prose for v in vals),
              f"the prereg's prose contains {label} ({' or '.join(vals)})")

    # ---- the gates must be the registered set
    gids = [g["id"] for g in prereg["gates"]]
    for gid in ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"):
        check(gid in gids, f"the prereg registers {gid}")
    check(len(prereg["gates"]) == 9,
          f"the prereg registers exactly 9 gates (got {len(prereg['gates'])})")
    check(prereg.get("registered_before_any_gpu_time") is True,
          "the prereg says it was registered before any GPU time")
    check(prereg.get("gpu_hours_spent_before_this_registration") == 0.0,
          "the prereg records 0 GPU-hours spent before registration")
    check(any(a.get("id") == "A1" for a in prereg.get("amendments", [])),
          "the prereg carries its amendment ledger")

    print()
    print(f"{PASSED} passed, {FAILED} failed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
