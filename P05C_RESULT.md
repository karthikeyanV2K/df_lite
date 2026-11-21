# P0.5c — headroom-controlled geometry re-run: the cap was the cap, and the boundary was not the boundary

**Date:** 2026-11-16
**Pre-registration:** `P05C_PREREG.json` (written before any P0.5c row existed and before any checkpoint was scored on any P0.5c condition; no amendments)
**Kind:** eval-only. No training, no checkpoint modified, no new weights.
**Rows:** `data/p05c_geom` — fresh seed **20261120**, 2,400 unique queries, **0** exact
(a, b, c, base) overlap against 615,454 known triples, max prompt 97.
**Cost:** 6 checkpoints × 6 cells × 600 rows = **21,600 greedy generations, 327 s GPU, $0.**

**Verdict in one line:** both cells that P0.5/P0.5b blamed on the 128-token context
block **were** context artifacts — `lead_zero` at k = 5 emits 4-character outputs
599–600/600 (P1 PASS 6/6) and `ans_w6` at k = 5 emits 4-character outputs 600/600
(P2 PASS 6/6) — but the third question went the other way: **h5·1337's +60-point
`ans_w5` jump is already present at k = 5**, with 26 slots of headroom and the answer
starting at token 102 (P4 **FAIL**). P0.5b's "it is the training-context boundary"
explanation is therefore **withdrawn**; the damage is a checkpoint-specific k-threshold
somewhere between k = 3 and k = 5, not a position effect. P5 fails as registered
(2/4 template-locked checkpoints reach the 20-point bar at k = 5).

---

## 1. Why this experiment exists

P0.5 and P0.5b each produced one dramatic result that turned out to sit at the edge of
the 128-token block:

| Source | Cell | Prompt vs block | Symptom |
|---|---|---|---|
| P0.5 §6.4 | `sch_lead_zero` (k = 6, line 19) | **132 > 128** (4 over) | 0.000 on 6/6, 600/600 one-character outputs |
| P0.5b | `k6:ans_w6` (line 18) | **126** (2 slots) | 0.000, exactly 2 characters on 6/6 |

Both symptoms match the remaining headroom exactly, so both are suspect as harness
caps. P0.5c re-runs the same manipulations where every cell has **≥ 16 tokens** of
generation headroom, which separates "the model decided to stop" from "the block
decided to stop". It also tests the one explanation P0.5b offered for its non-cap
anomaly: that h5·1337's k = 6 conditional penalty (+60 points) is a training-context
boundary effect.

## 2. Design (as registered)

Two demo counts, k = 4 and k = 5; 600 fresh rows per family per k. Six checkpoints,
each scored on rows from its own curriculum's policy (H5: query and demos with ≤ 2
carried columns; H6: natural ≤ 3 carries). Base 10, operand width 3.

| Cell | Prompt tokens | Headroom | Manipulation |
|---|---:|---:|---|
| `k4:base` | 80 | 48 | the row's own prompt |
| `k4:ans_w6` | 88 | 40 | demo answer = `00` + 4 digits (line 18, `=` at 11) |
| `k5:base` | 97 | 31 | the row's own prompt |
| `k5:ans_w5` | 102 | 26 | demo answer = `0` + 4 digits (line 17, `=` at 11) |
| `k5:ans_w6` | 107 | 21 | demo answer = `00` + 4 digits (line 18, `=` at 11) |
| `k5:lead_zero` | 112 | 16 | demo operands at width 4 with leading `0`, demo answer unchanged at 4 digits, line 19, `=` at 14 (P0.5's exact construction) |

Values are unchanged in every manipulation; only the rendering moves. The query line is
byte-identical to the base prompt in every cell (M2, 600/600).

## 3. Controls

| Control | Definition | Result | Verdict |
|---|---|---|---|
| **M1 ceiling** | same-k base exact ≥ 0.50 in all 12 base cells | min **0.9250** (h5·1337 k4); max 0.9900 | **PASS** |
| **M2 query preserved** | query line byte-identical to base | 600/600 in all 12 cells | **PASS** |
| **M3 geometry** | demo line length and `=` offset per condition | 600/600 in all 12 cells (16/11, 17/11, 18/11, 19/14) | **PASS** |
| **M4 headroom** | prompt + 4 ≤ 128 in every cell | min **16** tokens (both families) | **PASS** |

M1's floor matters: one base cell is 0.925, so a −90-point delta there is near the
measurable maximum, and P3's h5·1337 comparison is decided at the floor (below).

## 4. Results

Exact match, 600 rows per cell. Every value below is from
`runs/p05c_analysis.json`.

### 4.1 Exact match

| Cell | h5·1337 | h5·2024 | h5·7 | h6·1337 | h6·2024 | h6·7 |
|---|---:|---:|---:|---:|---:|---:|
| `k4:base` | 0.9250 | 0.9850 | 0.9767 | 0.9283 | 0.9683 | 0.9867 |
| `k4:ans_w6` | 0.2683 | 0.2117 | 0.9733 | 0.0267 | 0.3650 | 0.9667 |
| `k5:base` | 0.9400 | 0.9867 | 0.9783 | 0.9267 | 0.9733 | 0.9900 |
| `k5:ans_w5` | 0.0383 | 0.9050 | 0.9800 | 0.0350 | 0.7783 | 0.9467 |
| `k5:ans_w6` | 0.2800 | 0.2567 | 0.9783 | 0.0317 | 0.4250 | 0.9650 |
| `k5:lead_zero` | 0.0467 | 0.7333 | 0.9783 | 0.5017 | 0.7400 | 0.9800 |

### 4.2 Delta vs the same-k base, in points

| Cell | h5·1337 | h5·2024 | h5·7 | h6·1337 | h6·2024 | h6·7 |
|---|---:|---:|---:|---:|---:|---:|
| `k4:ans_w6` | −65.7 | −77.3 | −0.3 | −90.2 | −60.3 | −2.0 |
| `k5:ans_w5` | −90.2 | −8.2 | +0.2 | −89.2 | −19.5 | −4.3 |
| `k5:ans_w6` | −66.0 | −73.0 | −0.0 | −89.5 | −54.8 | −2.5 |
| `k5:lead_zero` | −89.3 | −25.3 | −0.0 | −42.5 | −23.3 | −1.0 |

Every non-base delta on the four non-immune checkpoints is significant by McNemar
against the same rows (p ≤ 4.6e-14). Seed 7's deltas are near zero and mostly not:
`ans_w5` p = 1 (h5) and 2.6e-6 (h6), `ans_w6` p = 1 / 7.3e-4, `lead_zero` p = 1 /
0.070.

### 4.3 Conditional penalty (1 − retention on rows correct under base), in points

| Cell | h5·1337 | h5·2024 | h5·7 | h6·1337 | h6·2024 | h6·7 |
|---|---:|---:|---:|---:|---:|---:|
| `k4:ans_w6` | +71.2 | +78.5 | +0.7 | +97.1 | +63.0 | +2.7 |
| `k5:ans_w5` | **+96.1** | +8.5 | +0.3 | +96.2 | +20.4 | +4.9 |
| `k5:ans_w6` | +71.8 | +74.0 | +0.7 | +96.6 | +56.7 | +2.9 |
| `k5:lead_zero` | +95.0 | +25.7 | +0.9 | +46.8 | +24.5 | +1.2 |

### 4.4 The k-axis now has five points

`ans_w5` conditional penalty, P0.5b (k = 1/2/3/6) plus P0.5c (k = 5):

| Model | k1 | k2 | k3 | k5 | k6 |
|---|---:|---:|---:|---:|---:|
| h5·1337 | +35.7 | +46.4 | +46.8 | **+96.1** | +95.7 |
| h5·2024 | +13.5 | +7.8 | +6.5 | +8.5 | +8.6 |
| h5·7 | +2.3 | +1.1 | +0.7 | +0.3 | +0.2 |
| h6·1337 | +97.4 | +97.9 | +97.0 | +96.2 | +97.8 |
| h6·2024 | +27.1 | +22.5 | +17.3 | +20.4 | +21.9 |
| h6·7 | +4.8 | +3.9 | +3.6 | +4.9 | +5.8 |

Three checkpoints are flat from k1 to k6 (range ≤5.2 points) and a fourth
(seed 7, h5) is flat within 2.1; h6·1337 is at ceiling from k1. One (h5·1337) has a
threshold between k = 3 and k = 5.

`ans_w6` delta, adding P0.5c's k = 4 and k = 5 to P0.5b's k = 1/2/3/6:

| Model | k1 | k2 | k3 | k4 | k5 | k6 |
|---|---:|---:|---:|---:|---:|---:|
| h5·1337 | −42.0 | −57.7 | −63.7 | −65.7 | −66.0 | −93.5 |
| h5·2024 | −57.0 | −72.7 | −73.0 | −77.3 | −73.0 | −98.5 |
| h5·7 | −0.8 | +0.0 | −0.3 | −0.3 | −0.0 | −98.5 |
| h6·1337 | −69.0 | −84.3 | −87.0 | −90.2 | −89.5 | −91.3 |
| h6·2024 | −38.5 | −55.7 | −61.3 | −60.3 | −54.8 | −95.0 |
| h6·7 | −2.5 | −2.5 | −3.8 | −2.0 | −2.5 | −98.5 |

From k3 to k5 the damage is essentially flat (largest move **5.5 points**, h6·2024,
and in the *recovering* direction). The k = 6 values are the ones that look different,
and those are the capped ones.

## 5. Registered predictions

| # | Prediction (abbreviated) | Result | Verdict |
|---|---|---|---|
| **P1** | `lead_zero` at k = 5 emits 1-character outputs < 0.10 on ≥ 5/6 | 0.0017 (h5·1337), 0.0000 ×5 — **6/6** | **PASS** |
| **P2** | `ans_w6` at k = 5 emits 4-character outputs ≥ 0.90 on ≥ 5/6 | 1.0000 ×6 — **6/6** | **PASS** |
| **P3** | \|Δ`ans_w6`\| ≥ \|Δ`ans_w5`\| at k = 5 on ≥ 3/4 template-locked | gaps **−24.2, +64.8, +0.3, +35.3** — 3/4 | **PASS** |
| **P4** | h5·1337 k5 `ans_w5` conditional penalty ≤ 0.757 **and** growth k5−k1 ≤ 0.40 | **0.9610**, growth **+0.6041** (k6 was 0.9572 / +0.6003) | **FAIL** |
| **P5** | seed 7 \|Δ`ans_w5`\| ≤ 10 on both **and** ≥ 3/4 TL \|Δ\| ≥ 20 | seed 7 **+0.2 / −4.3** (ok); TL **−90.2, −8.2, −89.2, −19.5** → **2/4** | **FAIL** |

## 6. What this settles

### 6.1 P0.5's one-character collapse was the context block

At k = 5, `lead_zero` is a **19-character demo line with 16 slots of headroom**, and it
emits 4-character outputs **599/600 and 600/600** — not 1 character. The one-character
collapse in P0.5 §6.4 does not reproduce off the edge. P0.5's "the answer-length decision
is read off the demo geometry" reading is **not restored**; P0.5b's cap reading is
correct for this cell.

The condition is still *damaging* — −89.3 (h5·1337), −42.5 (h6·1337), −25.3/−23.3
(2024 checkpoints), ≈0 (seed 7) — so a 19-character demo line is not inert. But it
changes three things at once (operand width, line length, `=` offset), and its damage
never exceeds `ans_w6`'s on any checkpoint. Notably h6·1337 loses **42.5** to
`lead_zero` but **89.2–89.5** to the *shorter* 17/18-character answer-width lines, so
line length per se is not the driver: the answer field is.

### 6.2 P0.5b's two-character collapse was also the context block

`ans_w6` at k = 5 is a **107-token prompt with 21 slots** and emits 4-character outputs
**600/600 on all six checkpoints**. At k = 6 (126 tokens, 2 slots) the same condition
emitted exactly 2 characters on all six. The output length equalled the headroom in
both cases; the model was not choosing a shorter answer. P0.5b's `k6:ans_w6` void cell
is confirmed as a cap artifact in the only way available: the condition runs clean one
demo earlier.

### 6.3 The width damage is k-invariant; the boundary explanation is dead

`ans_w6` costs −65.7 → −66.0 (h5·1337), −77.3 → −73.0 (h5·2024), −90.2 → −89.5
(h6·1337), −60.3 → −54.8 (h6·2024) from k = 4 to k = 5. Adding P0.5b's k ≤ 3 points,
the curve climbs through k = 2–3 and then is flat: there is no further damage to
accumulate. That is the signature of a **per-line local rule**, not an accumulating
position effect — and it is what P0.5b's majority-local result predicted.
But P4 fails, and it fails decisively. h5·1337's `ans_w5` conditional penalty is
**0.9610 at k = 5**, versus **0.9572 at k = 6** and 0.3569 at k = 1. The k = 6 cell was
blamed on the answer starting at token 120 (training max 118). At k = 5 the answer
starts at **token 102**, 12 tokens inside the training maximum, with 26 slots of
generation headroom — and the penalty is already at its maximum. **The jump is not a
training-context boundary effect.** What remains is a checkpoint-specific threshold
between k = 3 (0.468) and k = 5 (0.961); k = 4 was not run, so its location is not
localized further.

### 6.4 The two solution types survive at k = 5 — for seed 7

Seed 7 loses **+0.2 / −4.3** points to `ans_w5` at k = 5, while 1337 loses 90 and 2024
loses 8/20. The seed-7 immunity is stable across k = 1 → 6 in both families. P5 still
**fails as registered**, because the second conjunct required ≥ 3/4 template-locked
checkpoints at ≥ 20 points and only the two 1337 checkpoints clear it (h5·2024 is
8.2, h6·2024 is 19.5 — 0.5 points short). That is a threshold-line miss, not a
contradiction: the descriptive statement "seed 7 is immune, 1337 collapses" holds
at k = 5, and the 2024 checkpoints are intermediate, exactly as they were at k ≤ 3.

### 6.5 P3's one failure is a floor interaction, not a dose reversal

| Model | \|Δ`ans_w6`\| | \|Δ`ans_w5`\| | gap |
|---|---:|---:|---:|
| h5·1337 | 66.0 | **90.2** | **−24.2** |
| h5·2024 | 73.0 | 8.2 | +64.8 |
| h6·1337 | 89.5 | 89.2 | +0.3 |
| h6·2024 | 54.8 | 19.5 | +35.3 |

h5·1337's `ans_w5` accuracy is 0.0383 against a 0.9400 base: 90.2 of 94.0 available
points are already gone, so `ans_w6` cannot be more damaging in absolute points. The
registered rule counts this as a failure, correctly, but the ordering statement is
unmeasurable on that checkpoint. On the three checkpoints with room, +2 is worse than
+1 on all three, by 0.3–64.8 points.

## 7. What this does not settle

- **Where h5·1337's threshold sits.** k = 4 `ans_w5` was not run, so the jump is
  bounded only to (k = 3, k = 5]. A four-line 17-character demo block would localize it;
  that is a new cell and needs a new registration.
- **Why only h5·1337.** h5·2024 and both h6 checkpoints are flat or at ceiling on the
  same cells. h6·1337 is uninformative for growth (97.4 at k = 1). This is one
  checkpoint's brittleness, not a population effect.
- **`lead_zero` as a single variable.** It moves operand width, line length and `=`
  offset together by construction. P0.5c can say its one-character signature was the
  cap; it cannot attribute its residual damage to any one of the three.
- **Anything outside base 10 / width 3.** The battery is base 10, 3-digit operands, one
  demo policy per family, 600 rows per cell (≈ ±4 points at 0.5).
- **A mechanism.** These are response curves. Nothing here identifies a circuit.

## 8. Artifacts

| Item | Path |
|---|---|
| Pre-registration (no amendments) | `P05C_PREREG.json` |
| Rows (fresh, audit PASS) | `data/p05c_geom` (seed 20261120) |
| Generator | `data/gen_p05c.py` |
| Evaluator | `eval/p05c_eval.py` |
| Runner (resumable) | `scripts/run_p05c_eval.py` |
| Raw results (6 × 6 cells) | `runs/p05c_eval/*.json` |
| Analysis | `runs/p05c_analysis.json` |
| Analysis script | `scripts/p05c_analyze.py` |
| Headroom audit (backs P1/P2) | `scripts/context_audit.py`, `runs/context_audit.log` |
| Per-model logs | `runs_p05c_eval_*.log` |

```powershell
cd X:\Ai\df_lite
python data/gen_p05c.py --out_dir data/p05c_geom --seed 20261120
python scripts/run_p05c_eval.py
python scripts/p05c_analyze.py --eval_dir runs/p05c_eval --out runs/p05c_analysis.json
python scripts/context_audit.py
```

**Seeds burned by this experiment:** 20261120 (P0.5c rows). Prior burns stand: 1337,
7331, 4242, 987654, 121212, 31337, 31338, 20261117, 20261118, 20261119. (P0.6 and
P0.7, registered later the same day, burned 20261121 and 20261122.)

## 9. Corrections this forces

1. **P0.5b §4.3 / §8.2 / C1's parenthetical**: the h5·1337 k = 6 jump is **not** a
   training-context boundary effect. It is present at k = 5, 12 tokens inside the
   training maximum, with 26 slots of headroom. The boundary explanation is withdrawn;
   the empirical exception stands.
2. **P0.5 §6.4 / §12**: confirmed withdrawn the other way — the 19-character
   `lead_zero` line does not collapse to one character with headroom. The inference in
   P0.5b was right.
3. **P0.5b's k-axis statement** ("majority-local, one +60-point exception at the
   boundary") becomes: **majority-local, one +60-point exception at k ≥ 5 that is not
   a boundary effect.**
4. Nothing in P0.5b's width result, P0.5's value result, or the ladder changes.
