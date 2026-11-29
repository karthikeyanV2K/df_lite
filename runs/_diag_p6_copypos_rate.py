"""WHY does the training-time copy-position rate (0.0063) disagree with the
offline prevalence (0.0159) by a factor of 2.5?

Both claim to measure the same thing with the same canonical rule
(`train/pretrain_ul.py copy_mask`). This settles it by MEASUREMENT:

  1. parse the real arm logs -> the exact training-time rate and the implied
     number of hits per 1025-token window;
  2. re-compute the rate on the REAL corpus with the trainer's own
     `copy_mask_batch`, over many random windows;
  3. re-compute it with the prevalence script's own formula, over the same
     windows.

If (2) and (3) agree with each other but not with the log, the discrepancy is
in the DENOMINATOR the report uses. If they disagree with each other, the two
implementations measure different things.

Read-only. Touches no checkpoint.
"""
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from pretrain_ul import copy_mask, copy_mask_batch  # noqa: E402

RUNS = ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6"
CORPUS = ROOT / "kaggle" / "out_data" / "pretrain_data" / "train.bin"
BLOCK = 1024
POSITIONS_PER_RANK_STEP = 8 * BLOCK * 2   # batch 8 x accum 2, one rank

print("=" * 72)
print("1. what the arm logs say")
print("=" * 72)
for arm in ("A0", "A1", "A2", "A3"):
    log = RUNS / f"{arm}_rank0.log"
    if not log.exists():
        continue
    txt = log.read_text(encoding="utf-8", errors="replace")
    hits = [int(m) for m in re.findall(r"copypos (\d+)", txt)]
    if not hits:
        continue
    rate = sum(hits) / (len(hits) * POSITIONS_PER_RANK_STEP)
    per_window = sum(hits) / len(hits) / 16.0   # 16 windows per rank per step
    print(f"  {arm}: {len(hits):3d} log lines  sum={sum(hits):7d}  "
          f"rate={rate:.5f}  hits per 1025-token window = {per_window:.2f}")

print()
print("=" * 72)
print("2. the prevalence script's own number, and what it implies")
print("=" * 72)
import json
rp = json.loads((RUNS / "repeat_prevalence.json").read_text(encoding="utf-8"))
for row in rp["train"]:
    k = row["k"]
    hits_per_window = row["hits"] / row["positions"] * BLOCK
    print(f"  k={k:2d}: prevalence={row['prevalence']:.5f}  "
          f"hits per 1024-token window = {hits_per_window:.2f}")

print()
print("=" * 72)
print("3. re-measure on the REAL corpus, both implementations, same windows")
print("=" * 72)
if not CORPUS.exists():
    print(f"  corpus not found at {CORPUS}")
    raise SystemExit(0)

arr = np.memmap(CORPUS, dtype=np.uint16, mode="r")
n = int(arr.shape[0])
print(f"  corpus: {n:,} tokens")

rng = np.random.default_rng(20261129)
N = 200
starts = rng.integers(0, n - BLOCK - 1, size=N)

# (a) the trainer's implementation: 1025-token rows, mask[1:], denominator 1024
import torch  # noqa: E402
tr_hits = 0
tr_pos = 0
for s in starts:
    row = np.asarray(arr[s:s + BLOCK + 1]).astype(np.int64)
    m = copy_mask_batch(torch.from_numpy(row)[None, :], 8)[0].numpy()
    tr_hits += int(m.sum())
    tr_pos += m.shape[0]

# (b) the prevalence script's implementation: 1024-token rows, mask over 1024
pv_hits = 0
pv_pos = 0
for s in starts:
    row = np.asarray(arr[s:s + BLOCK]).astype(np.int64)
    m = copy_mask(row, 8)
    pv_hits += int(m.sum())
    pv_pos += len(row)

print(f"  windows: {N}")
print(f"  (a) trainer  (1025-row, mask[1:]): hits={tr_hits:6d} "
      f"positions={tr_pos:8d}  rate={tr_hits/tr_pos:.5f}  "
      f"hits/window={tr_hits/N:.2f}")
print(f"  (b) prevalence (1024-row, mask)   : hits={pv_hits:6d} "
      f"positions={pv_pos:8d}  rate={pv_hits/pv_pos:.5f}  "
      f"hits/window={pv_hits/N:.2f}")
print()
print(f"  the two implementations differ by a factor of "
      f"{(tr_hits/tr_pos) / (pv_hits/pv_pos):.3f}")
print(f"  the training log's rate (A1) was 0.0063; "
      f"(a)={tr_hits/tr_pos:.5f}  (b)={pv_hits/pv_pos:.5f}")
