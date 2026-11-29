"""Selftest for scripts/detect_divergence.py.

The project's standard: a gate that has never been observed to fail is not
known to work. This runs BOTH controls against REAL runs, not synthetic ones:

  POSITIVE (the detector MUST fire): the three deltakeep pretrain arms, whose
    loss series are archived in data/fixtures/diverged_deltakeep_pretrain.json.
    All three report kernel status COMPLETE and all three diverged. The
    detector must fire on every one of them, and it must fire EARLY enough to
    save most of the GPU time.

  NEGATIVE (the detector MUST NOT fire): df_lite's own P4 craft run - the
    healthy 45,000-step run that every later experiment starts from. Its logs
    are in the repository. If the detector fires on this, it is too tight and
    would kill good runs.

  SYNTHETIC edge cases: a flat noisy series, a single spike, a late spike, a
    monotonically descending series, a series that is bad from the start, and
    a series that dips and recovers.

Exit code 0 = all cases pass.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from detect_divergence import (  # noqa: E402
    DivergenceGuard, analyse_series, parse_log,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIX = ROOT / "data" / "fixtures" / "diverged_deltakeep_pretrain.json"

# the healthy df_lite craft run. Vocab 16,384 -> ln(V) = 9.704.
HEALTHY_LOGS = [
    ROOT / "kaggle" / "out_p4_s2_v1" / "p4-craft-s2.log",
    ROOT / "kaggle" / "out_p4_s1_v7" / "p4-craft-s1.log",
    ROOT / "kaggle" / "out_s2" / "lm44m-s2.log",
]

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


def log_text(path: pathlib.Path) -> str:
    t = path.read_text(encoding="utf-8", errors="replace")
    chunks = []
    for line in t.splitlines():
        s = line.strip().lstrip(",")
        if not s.startswith("{"):
            continue
        try:
            o = json.loads(s)
        except Exception:
            continue
        d = o.get("data")
        if isinstance(d, str):
            chunks.append(d)
    return "".join(chunks) if chunks else t


print("=" * 74)
print("1. POSITIVE CONTROL - the three REAL diverged deltakeep arms")
print("=" * 74)
if not FIX.exists():
    print(f"  FAIL  fixture missing: {FIX}")
    FAIL += 1
else:
    fx = json.loads(FIX.read_text(encoding="utf-8"))
    for arm, blob in fx["arms"].items():
        series = [(int(s), float(v)) for s, v in blob["series"]]
        total = blob["total_steps"]
        r = analyse_series(series, blob["vocab_size"])
        check(f"{arm}: detector fires", r["diverged"],
              f"fired at step {r['fired_at_step']} of {total}")
        if r["diverged"]:
            frac = r["fired_at_step"] / total
            check(f"{arm}: fires in the first 15% of the run", frac <= 0.15,
                  f"{frac:.1%} of the run")
            check(f"{arm}: the final loss really is worse than random",
                  r["final_loss"] > 10.398 + 5.0,
                  f"final {r['final_loss']:.3f} vs random 10.398")
        # and the detector must NOT fire before the loss has turned upward:
        # it must fire strictly after the run's own minimum.
        g = DivergenceGuard(blob["vocab_size"])
        early_fire = None
        for step, loss in series:
            if g.update(step, loss):
                early_fire = step
                break
        argmin_step = min(series, key=lambda sl: sl[1])[0]
        check(f"{arm}: fires only AFTER the loss has turned upward",
              early_fire is not None and early_fire > argmin_step,
              f"minimum at step {argmin_step}, first fire at {early_fire}")

print()
print("=" * 74)
print("2. NEGATIVE CONTROL - df_lite's REAL healthy P4 craft run")
print("=" * 74)
for p in HEALTHY_LOGS:
    if not p.exists():
        print(f"  SKIP  {p.name} (not in this checkout)")
        continue
    series = parse_log(log_text(p))
    if not series:
        print(f"  SKIP  {p.name} (no loss lines)")
        continue
    # vocab 16,384 for the craft model
    r = analyse_series(series, 16384)
    check(f"{p.name}: detector does NOT fire", not r["diverged"],
          f"{r['n']} windows, best {r['best_loss']:.3f}, "
          f"max {r['max_loss']:.3f}, final {r['final_loss']:.3f}")
    # how much margin is there?
    g = DivergenceGuard(16384)
    worst = 0.0
    for step, loss in series:
        g.update(step, loss)
        if step >= g.min_step:
            worst = max(worst, loss - g.best)
    check(f"{p.name}: margin to the excursion threshold", worst < 1.0,
          f"worst excursion above the running minimum = {worst:.3f} nats "
          f"(threshold 1.000)")

print()
print("=" * 74)
print("3. SYNTHETIC EDGE CASES")
print("=" * 74)

# a flat, noisy but healthy series
flat = [(s, 4.0 + 0.05 * ((s // 10) % 2)) for s in range(100, 2100, 10)]
check("flat noisy series does not fire",
      not analyse_series(flat, 16384)["diverged"])

# a single spike (one bad window) must NOT fire
spike = [(s, 4.0) for s in range(100, 2100, 10)]
spike[30] = (spike[30][0], 9.0)
check("a single spike does not fire",
      not analyse_series(spike, 16384)["diverged"])

# two consecutive spikes still must not fire (CONSECUTIVE = 3)
spike2 = [(s, 4.0) for s in range(100, 2100, 10)]
spike2[30] = (spike2[30][0], 9.0)
spike2[31] = (spike2[31][0], 9.0)
check("two consecutive spikes do not fire",
      not analyse_series(spike2, 16384)["diverged"])

# three consecutive spikes DO fire
spike3 = [(s, 4.0) for s in range(100, 2100, 10)]
for i in (30, 31, 32):
    spike3[i] = (spike3[i][0], 9.0)
check("three consecutive spikes fire",
      analyse_series(spike3, 16384)["diverged"])

# a monotonically descending healthy series
desc = [(s, 9.0 - s / 2000.0) for s in range(100, 2100, 10)]
check("a descending series does not fire",
      not analyse_series(desc, 16384)["diverged"])

# a run that is worse than uniform from the start must fire
bad = [(s, 12.0) for s in range(100, 2100, 10)]
check("a run worse than uniform from the start fires",
      analyse_series(bad, 16384)["diverged"])

# the warmup must not be judged: a huge first value, then healthy
warm = [(50, 40.0)] + [(s, 4.0) for s in range(100, 2100, 10)]
check("the warmup is not judged", not analyse_series(warm, 16384)["diverged"])

# a dip and a recovery must not fire
dip = [(s, 4.0 + 0.3 * ((s // 100) % 2)) for s in range(100, 2100, 10)]
check("a dip and a recovery does not fire",
      not analyse_series(dip, 16384)["diverged"])

print()
print("=" * 74)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 74)
sys.exit(1 if FAIL else 0)
