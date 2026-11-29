"""How precise was the REGISTERED G0 reference, and where does the true rate sit?

The registered G0 band is [1.59%/2, 1.59%*2] = [0.795%, 3.18%], built around
a reference of 0.0159 that came from a **48-window** measurement
(`scripts/repeat_prevalence.py --windows 48`). This script asks the question
that decides whether G0's failure means anything:

  1. what is the TRUE k=8 copy-position rate on this corpus, measured over
     many more windows;
  2. what is the SAMPLING ERROR of the 48-window estimator itself, by
     bootstrapping it - i.e. how often would a 48-window run have produced
     0.0159 if the true rate were the measured one;
  3. are the arms' measured rates consistent with the true rate;
  4. the same for k=16, which is A3's arm.

If the reference's own 95% interval is wider than the band the gate uses,
then the band is narrower than the measurement error of the thing it is
built on, and a FAIL cannot be read as "the intervention was wrong".

Read-only.
"""
import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from pretrain_ul import copy_mask  # noqa: E402

RUNS = ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6"
CORPUS = ROOT / "kaggle" / "out_data" / "pretrain_data" / "train.bin"
BLOCK = 1024
POS_PER_RANK_STEP = 8 * BLOCK * 2

arr = np.memmap(CORPUS, dtype=np.uint16, mode="r")
n = int(arr.shape[0])

rng = np.random.default_rng(20261129)
N = 1000
starts = rng.integers(0, n - BLOCK - 1, size=N)

per_window_hits = {8: [], 16: []}
for s in starts:
    row = np.asarray(arr[s:s + BLOCK]).astype(np.int64)
    for k in (8, 16):
        per_window_hits[k].append(int(copy_mask(row, k).sum()))

print("=" * 74)
print("1. THE TRUE RATE, measured over", N, "windows")
print("=" * 74)
true_rate = {}
for k in (8, 16):
    h = np.array(per_window_hits[k], dtype=float)
    p = h.sum() / (N * BLOCK)
    se = np.sqrt(p * (1 - p) / (N * BLOCK))
    true_rate[k] = p
    print(f"  k={k:2d}: true rate = {p:.5f}  (hits/window {h.mean():.2f}, "
          f"SE {se:.5f})")

print()
print("=" * 74)
print("2. HOW PRECISE WAS THE 48-WINDOW REFERENCE?")
print("=" * 74)
rp = json.loads((RUNS / "repeat_prevalence.json").read_text(encoding="utf-8"))
for row in rp["train"]:
    k = row["k"]
    if k not in true_rate:
        continue
    obs = row["prevalence"]
    h = np.array(per_window_hits[k], dtype=float)
    # bootstrap the 48-window ESTIMATOR under the measured true rate
    boot = []
    for _ in range(4000):
        pick = rng.choice(h, size=48, replace=True)
        boot.append(pick.sum() / (48 * BLOCK))
    boot = np.array(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    frac = float((boot >= obs).mean())
    band_lo = obs / 2
    band_hi = obs * 2
    inside = band_lo <= true_rate[k] <= band_hi
    print(f"  k={k:2d}: reference {obs:.5f} (48 windows) | "
          f"48-window bootstrap 95% CI [{lo:.5f}, {hi:.5f}]")
    print(f"        true rate {true_rate[k]:.5f} lies INSIDE that CI: "
          f"{lo <= true_rate[k] <= hi}")
    print(f"        the G0 band around the reference is [{band_lo:.5f}, "
          f"{band_hi:.5f}]")
    print(f"        the TRUE rate is inside the G0 band: {inside} | "
          f"the reference's own 95% CI fits inside the band: "
          f"{band_lo <= lo and hi <= band_hi}")
    print(f"        P(a 48-window run gives >= the reference) = {frac:.3f}")
    print()

print("=" * 74)
print("3. ARE THE ARMS' MEASURED RATES CONSISTENT WITH THE TRUE RATE?")
print("=" * 74)
for arm, k in (("A0", 8), ("A1", 8), ("A2", 8), ("A3", 16)):
    log = RUNS / f"{arm}_rank0.log"
    if not log.exists():
        continue
    txt = log.read_text(encoding="utf-8", errors="replace")
    hits = [int(m) for m in re.findall(r"copypos (\d+)", txt)]
    if not hits:
        continue
    obs_rate = sum(hits) / (len(hits) * POS_PER_RANK_STEP)
    n_windows = len(hits) * 16
    h = np.array(per_window_hits[k], dtype=float)
    boot = np.array([rng.choice(h, size=n_windows, replace=True).sum()
                     / (n_windows * BLOCK) for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    inside = lo <= obs_rate <= hi
    print(f"  {arm} (k={k:2d}): observed {obs_rate:.5f} over {n_windows} "
          f"windows | 95% CI [{lo:.5f}, {hi:.5f}] | consistent: {inside}")
