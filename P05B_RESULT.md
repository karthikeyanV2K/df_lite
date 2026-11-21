# P0.5b — the geometry dissociation ladder

**Status: COMPLETE — one of the 14 cells per family is VOID (it hit the 128-token
generation ceiling). Follow-up P0.5c (2026-11-16, `P05C_RESULT.md`) confirmed the
void cell was the cap and falsified this document's boundary explanation for the
h5·1337 k = 6 jump; corrections are inline in §4.3, §7 and §8.**

**Verdict in one line: answer-field width is a real, dose-like, seed-split
constraint at k ≤ 3 — seed 7 loses ≤ 3.8 points where seeds 1337/2024 lose
38–87 — but the cell built to separate absolute position from a per-line local
rule, `ans_w6` at k = 6, exceeded the generation headroom and is void; the
`ans_w5` k-axis is flat on 3/4 template-locked checkpoints within 5.2 points, so
the mechanism reading is majority-local but not decided.**

> **This experiment also caught a defect in P0.5.** `sch_lead_zero` — the 19-char
> demo line that produced the one-character collapse — is **132 tokens against a
> 128-token block**. Its input was truncated and its answer began past the
> context limit. That cell is invalid. P0.5's §6.4 mechanism claim, the M2
> "failure", P6's first conjunct, and C1's strongest geometry bullet are
> corrected in `P05_RESULT.md` §12, `SYNTHESIS.md` C1, and `AUDIT.md` §9.

---

## 1. What was asked

P0.5 established that demo-block geometry is first-order while arithmetic values
are nearly free. It could not say **which** geometry variable binds, because its
conditions moved three of them together: total line length, the character offset
of `=`, and operand field width. It also could not tell an **absolute-position**
binding (the answer is tied to a character offset in the whole prompt, so damage
should grow with the number of demo lines) from a **per-line local rule** (each
line's answer field is 4 characters, so damage should be independent of k).

P0.5b was registered to separate them by moving one variable at a time:

- `ans_w5`: demo answer rendered as 5 digits (one leading `0`). Line 16 → 17,
  `=` stays at 11, operand width and arity unchanged, **value unchanged**.
- `ans_w6`: same with two leading zeros. Line 16 → 18, `=` stays at 11.
- k ∈ {1, 2, 3, 6}: the same per-line change repeated k times. The per-line rule
  is identical at every k; only the count of shifted lines — and therefore the
  query's absolute start — changes.

## 2. Design, rows, and pre-read amendments

Registered in `P05B_PREREG.json` before any row existed. Three amendments were
written **before the read** (A1–A3 in that file):

- **A1**: count rules made explicit (P1/P2 pass on ≥ 3/4 template-locked
  checkpoints; P5 on both seed-7; P6 descriptive n/4).
- **A2**: M1's ceiling floor changed from 0.80 to 0.50, and P2's primary
  statistic changed from raw absolute delta to the **conditional penalty**
  (1 − retention on rows the checkpoint gets right under base at the same k).
  Reason: P0.4 measured k = 1 at 0.610–0.784, so a 0.80 floor would have voided
  the k = 1 cell by construction, and raw deltas are ceiling-limited in the
  direction of P2's hypothesis. The first cell scored (k1:base = 0.6117)
  confirmed this was necessary.
- **A3**: generation-count arithmetic corrected to 8,400 per checkpoint /
  50,400 total.

**Rows.** Seed **20261119**, 600 per cell, 4,800 unique query triples, **zero
exact (a,b,c,base) overlap** against 610,654 known triples (all six CPT
train+val sets, every `p02_common` split, both P0.5 row sets). Audit PASS:
policy cap respected, answer round-trip, context fits, 4,800/4,800 unique.
Families as in P0.5: H5 checkpoints on ≤ 2-carry rows, H6 on natural ≤ 3-carry
rows.

**Cost.** 6 checkpoints × 14 cells × 600 rows = **50,400 generations**, 2,333 s
(~39 min) GPU, $0.

## 3. The context-headroom audit — and the void cell

The M3 geometry asserts checked every rendered demo line's length and `=`
offset. They did **not** check the one thing that turns out to matter: whether
the prompt plus a complete answer fits inside the model's 128-token block. A
post-hoc audit (M4) found one cell over the line:

| Cell (k = 6) | max prompt | generation headroom | valid? |
|---|---:|---:|---|
| `base` | 114 | 14 | yes |
| `ans_w5` | 120 | 8 | yes |
| **`ans_w6`** | **126** | **2** | **NO** |
| `ans_w3` | 108 | 20 | yes |
| `arity2_w5` | 114 | 14 | yes |

All k ≤ 3 cells have ≥ 59 slots of headroom and are valid.

**The evidence that the k = 6 `ans_w6` cell is a harness cap, not a model
decision:** every one of the six checkpoints emitted **exactly 2 characters,
600/600**, and 2 is exactly the number of positions left. At k ≤ 3 the *same
condition* emits 4-character outputs (4-digit fraction 0.958–0.998) and the
damage is ordinary arithmetic damage. The k = 6 output length is the headroom,
not a choice. The cell is **void** for mechanism, and so is P1, whose comparison
is defined there.

The same audit, run over P0.5's conditions, found a worse case:
**`sch_lead_zero` = 132 tokens, four over the block.** The input itself was
truncated. That is the subject of §7.

## 4. Results

### 4.1 Every cell

Exact match, 600 fresh rows per cell. Cells marked † are void.

| Cell | h5·1337 | h5·2024 | h5·7 | h6·1337 | h6·2024 | h6·7 |
|---|---|---|---|---|---|---|
| `k1:base` | 0.6117 | 0.7433 | 0.7283 | 0.6983 | 0.7883 | 0.7917 |
| `k1:ans_w5` | 0.4100 | 0.6667 | 0.7200 | 0.0233 | 0.6050 | 0.7617 |
| `k1:ans_w6` | 0.1917 | 0.1733 | 0.7200 | 0.0083 | 0.4033 | 0.7667 |
| `k2:base` | 0.8650 | 0.9167 | 0.9033 | 0.8617 | 0.9100 | 0.9433 |
| `k2:ans_w5` | 0.4800 | 0.8517 | 0.8967 | 0.0183 | 0.7250 | 0.9117 |
| `k2:ans_w6` | 0.2883 | 0.1900 | 0.9033 | 0.0183 | 0.3533 | 0.9183 |
| `k3:base` | 0.9183 | 0.9767 | 0.9683 | 0.9000 | 0.9617 | 0.9833 |
| `k3:ans_w5` | 0.5083 | 0.9183 | 0.9667 | 0.0300 | 0.8017 | 0.9517 |
| `k3:ans_w6` | 0.2817 | 0.2467 | 0.9650 | 0.0300 | 0.3483 | 0.9450 |
| `k6:base` | 0.9350 | 0.9850 | 0.9850 | 0.9133 | 0.9500 | 0.9850 |
| `k6:ans_w5` | 0.0400 | 0.9033 | 0.9833 | 0.0217 | 0.7567 | 0.9317 |
| `k6:ans_w6` † | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `k6:ans_w3` | 0.7567 | 0.4850 | 0.7400 | 0.0417 | 0.4450 | 0.9383 |
| `k6:arity2_w5` | 0.8800 | 0.9067 | 0.9717 | 0.9000 | 0.7483 | 0.9850 |

The base rises with k exactly as P0.4 predicted (template-locked mean
0.710 → 0.888 → 0.939 → 0.946), and every k = 6 cell except `ans_w6` is inside
14 slots of headroom.

### 4.2 The valid width result: +2 is worse than +1, and seed 7 is immune

At k ≤ 3 the manipulation is local and valid. Delta vs the same-k base, in
points:

| k | Condition | h5·1337 | h5·2024 | h5·7 | h6·1337 | h6·2024 | h6·7 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `ans_w5` | −20.2 | −7.7 | −0.8 | −67.5 | −18.3 | −3.0 |
| 1 | `ans_w6` | −42.0 | −57.0 | −0.8 | −69.0 | −38.5 | −2.5 |
| 2 | `ans_w5` | −38.5 | −6.5 | −0.7 | −84.3 | −18.5 | −3.2 |
| 2 | `ans_w6` | −57.7 | −72.7 | +0.0 | −84.3 | −55.7 | −2.5 |
| 3 | `ans_w5` | −41.0 | −5.8 | −0.2 | −87.0 | −16.0 | −3.2 |
| 3 | `ans_w6` | −63.7 | −73.0 | −0.3 | −87.0 | −61.3 | −3.8 |

Two statements follow.

1. **The width axis is dose-like on the valid cells.** `ans_w6` is worse than
   `ans_w5` by **19.2–67.2 points** on the three template-locked checkpoints
   with headroom (h5·1337, h5·2024, h6·2024). The fourth (h6·1337) is already at
   floor under `ans_w5` (0.018–0.030), so it cannot separate.
2. **The same seed split P0.5 found now holds for answer-field padding.** Seed 7
   loses **≤ 2.5 / ≤ 2.5 / ≤ 3.8 points** to `ans_w6` at k = 1/2/3 (worst of the
   two families); seeds 1337 and 2024 lose **38–87**. This replicates the
   template-matcher vs calculator distinction on a fresh row seed and a different
   manipulation.

### 4.3 The k-axis for `ans_w5`: majority-local, one 60-point exception

Conditional penalty (1 − retention on base-correct rows), in points:

| k | h5·1337 | h5·2024 | h5·7 | h6·1337 | h6·2024 | h6·7 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | +35.7 | +13.5 | +2.3 | +97.4 | +27.1 | +4.8 |
| 2 | +46.4 | +7.8 | +1.1 | +97.9 | +22.5 | +3.9 |
| 3 | +46.8 | +6.5 | +0.7 | +97.0 | +17.3 | +3.6 |
| 6 | **+95.7** | +8.6 | +0.2 | +97.8 | +21.9 | +5.8 |
| k6 − k1 | **+60.0** | −4.8 | −2.1 | +0.4 | −5.1 | +1.0 |

The template-locked mean is flat from k = 1 to k = 3 (43.4 → 43.7 → 41.9) and
rises 14.1 points at k = 6, entirely because of h5·1337. Three of the four
template-locked checkpoints are within **5.2 points** of flat; the registered
5.0-point rule fails on h6·2024 by **0.13 points**. h5·1337 is the exception:
its penalty doubles at k = 6, and its k = 6 `ans_w5` cell is the only valid cell
where a one-character minority appears (41/600 outputs of length 1, all 41 the
correct leading digit; the other 559 are 4-character outputs with 4.3% exact).

That exception was **read as** an absolute-position boundary effect: the k = 6
`ans_w5` answer starts at token 120, past the longest sequence the models were
trained on (118 tokens; answer start 114). k = 3 starts at 66. The design could
not prove it, because the checkpoint also has the largest local width sensitivity
and the decisive separating cell is void.

**Superseded (P0.5c, `P05C_RESULT.md`): the boundary reading is wrong.** At
k = 5 the same checkpoint's `ans_w5` conditional penalty is **+96.1** (vs +95.7
at k = 6, +35.7 at k = 1). At k = 5 the answer starts at **token 102**, 12 tokens
inside the training maximum, with 26 slots of generation headroom — and the
penalty is already at its ceiling. The jump is a checkpoint-specific threshold
somewhere between k = 3 (+46.8) and k = 5 (+96.1), not a context-boundary effect.
k = 4 `ans_w5` was not run, so it is localized no further.

### 4.4 The arity positive control

`arity2_w5` is 2-operand demos with 5-wide operands and a 4-digit answer: exactly
16 characters, `=` at 11 — the same geometry as baseline. It stays within 20
points on **5/6** checkpoints (−5.5, −7.8, −1.3, −1.3, **−20.2**, +0.0). This
replicates P0.5's fixed-geometry control on fresh rows; h6·2024 misses the
20-point line by 0.2.

### 4.5 Truncation is not the driver

`ans_w3` truncates the demo answer to 3 digits — it changes length (−1) **and**
makes the demo value wrong. It is *less* damaging than `ans_w5` on 3/6
checkpoints (e.g. h5·1337 0.7567 vs 0.0400; h6·7 0.9383 vs 0.9317; h6·1337
0.0417 vs 0.0217), and on h6·7 it costs only 4.7 points while `ans_w5` costs
5.3. On h5·7 the ordering flips (24.5 vs 0.2). The demo's arithmetic value is
still nearly free on balance; the width/length is what moves the score. This is
P0.5's content result reproducing on a new seed, not a new mechanism.

## 5. Controls

| Control | Definition | Result | Verdict |
|---|---|---|---|
| **M1 ceiling** | base ≥ 0.50 at every cell (A2) | min **0.6117** (k1, h5·1337) | **PASS** 24/24 |
| **M2 query preserved** | query line byte-identical in every cell | 600/600 in all 28 cells | **PASS** |
| **M3 geometry** | demo line length and `=` offset per condition | 600/600 in all 28 cells | **PASS** |
| **M4 context headroom** (post-hoc) | prompt + 4 answer tokens ≤ 128 | `k6:ans_w6` = 126 → 2 slots | **FAIL 1/28** |

M4 was not in the prereg. It was added after the read because the output length
in `k6:ans_w6` was exactly the remaining headroom. It invalidates that cell and
P1; it does not change any other cell.

## 6. Registered predictions

| # | Prediction | Result | Verdict |
|---|---|---|---|
| **P1** | at k = 6, \|Δ`ans_w6`\| > \|Δ`ans_w5`\| by ≥ 5 pp on ≥ 3/4 | 2/4 by the count (gaps +4.0, +90.3, +2.2, +75.7) — but the k = 6 `ans_w6` cell is **void** | **VOID** (registered count 2/4) |
| **P2** | conditional `ans_w5` penalty grows k1 → k6 by ≥ 5 pp on ≥ 3/4 | 1/4 (h5·1337 +60.0; others −5.1 to +0.4) | **FAIL** |
| **P3** | the registered alternative: flat (< 5 pp) on ≥ 3/4 | 2/4 by the letter; **3/4 within 5.2 pp** (h6·2024 is 5.13) | **FAIL** (descriptive: majority-local) |
| **P4** | at k = 6, `arity2_w5` within 20 pp on ≥ 5/6 | 5/6 (h6·2024 −20.2) | **PASS** |
| **P5** | seed 7 `ans_w5` at k = 6 within 10 pp | −0.2, −5.3 | **PASS 2/2** |
| **P6** | descriptive: \|Δ`ans_w3`\| ≥ \|Δ`ans_w5`\| at k = 6 | 2/4 (only the two 2024 checkpoints) | **descriptive, 2/4** |

**Two pass, two fail, one void, one descriptive.** The two failures are the
mechanism result and they point the same way: the k-axis does **not** show
monotone accumulation. P3 misses its own 5-point rule by 0.13 points on one
checkpoint, so the honest description is *majority-local with one strong
exception*, not "inconclusive".

## 7. The correction this forces to P0.5

The M4 audit was run over P0.5 as well as P0.5b. P0.5's `sch_lead_zero` —
operands rendered at width 4 with a leading zero, values unchanged, demo line
16 → 19 characters — produces a **132-token prompt**. The block is 128. The
evaluator slices `idx[:, -block_size:]`, so the first four characters were
dropped and the answer began at/past the context limit.

**What that means for the P0.5 record:**

| P0.5 item | Was reported | Corrected status |
|---|---|---|
| §6.4 "the universal break, and it is a length decision" | 0.000 on 6/6, 600/600 one-character outputs, correct leading digit 483–599 | **INVALID** — prompt 132 > 128; input truncated; output length is at the context edge |
| M2 null control | FAIL 0/6, reclassified as a schema condition | **VOID** — there is no valid null control in the battery; the attempted one was over the block |
| P6 first conjunct ("lead_zero reproduces base within 3 points") | FAIL 0/6 | **VOID** |
| P6 second conjunct ("arity2_w5 recovers at most 10 points") | FAIL 2/6 | **FAIL as registered** — the opposite happened (arity2_w5 recovered 70–90 points), which is the §6.5 prose finding, not a length effect |
| C1 "geometry is the carrier: 3 chars → 1 correct digit" | headline bullet | **WITHDRAWN** |
| "Two solution types from one recipe" | seed 7 10–20× more robust | **SURVIVES** — every cell it rests on is valid (prompts ≤ 120) |

**What survives in P0.5, unchanged:** values are nearly free (±1/±7/±50/shuffled
≤ 0.2; random ≤ 6.2), degenerate values are fatal (zeros −87.4), arity is nearly
free at matched line length (−2…−20 at 16 chars vs −71…−94 at 12), `no_equals`
is catastrophic on 4/6, base-9 demos flip the base on queries that admit it
(0.004–0.029 no-`9` vs 0.45–0.64 has-`9`), and the two solution types.

**What changes:** "the answer-length decision is read off the demo geometry" is
not supported. What remains is a **per-line** answer-field constraint
(`ans_w5`/`ans_w6` are valid and damaging, seed-split) plus one checkpoint-specific
k-threshold on h5·1337 — which P0.5c showed is **not** a k = 6 boundary effect. C1's
template constraint is now **within a line**, not an absolute offset across the block.

## 8. Verdict

1. **Answer-field width is real and dose-like at k ≤ 3.** One leading zero costs
   **0.2–87.0** points depending on seed; two leading zeros cost **38–87** on the
   template-locked seeds and **≤ 3.8** on seed 7. This is a valid, fresh-row
   replication of the two solution types, on a new manipulation.
2. **The k-axis is majority-local.** The `ans_w5` conditional penalty is flat
   within 5.2 points on 3/4 template-locked checkpoints. One checkpoint
   (h5·1337) doubles at k ≥ 5. P0.5b attributed that to the edge of the trained
   context (k = 6, answer start 120 vs training max 118); **P0.5c falsified that
   attribution** — the same +96.1 penalty is present at k = 5, answer start 102,
   26 slots of headroom (`P05C_RESULT.md` §6.3). It is a checkpoint-specific
   k-threshold, not a boundary effect.
3. **The absolute-position hypothesis is not decided *by this experiment*.** The
   cell that would have decided it, `ans_w6` at k = 6, is a 2-slot context cap and
   is void. P0.5b's central prediction pair (P2/P3) therefore fails to produce a
   verdict; the descriptive lean is local. P0.5c then decided it: the same cell at
   k = 5 runs clean (600/600 four-character) and width damage is flat k = 4→5, so
   the binding is **per line** (`P05C_RESULT.md` §6.2–6.3).

**The honest headline: P0.5b confirms the width effect, weakens the
absolute-position reading, and invalidates the single most dramatic number in
P0.5.**

## 9. What this does not settle — P0.5c

The next experiment is short and decisive. It keeps every prompt at least 16
tokens inside the block and puts the cliff where it can be seen:

| Cell | Prompt | Headroom | Question |
|---|---:|---:|---|
| `base` k = 5 | 97 | 31 | baseline |
| `ans_w5` k = 5 | 102 | 26 | does h5·1337's k = 6 jump survive one step earlier? |
| `ans_w6` k = 4 | 88 | 40 | local width damage without the boundary |
| `ans_w6` k = 5 | 107 | 21 | does +2 chars degrade before the cap? |
| `lead_zero` k = 5 | 112 | 16 | **does the 1-character collapse survive off the edge?** |

Five cells × 600 rows × 6 checkpoints = 18,000 generations, ~25 min. Registered
predictions would be: (a) if `lead_zero` k = 5 still emits 1 character at 0.000,
P0.5's geometry claim is restored; if it returns 4 characters, the P0.5 result
was the cap; (b) if `ans_w6` k = 5 is fine and k = 6 is capped, the width effect
is local; if k = 5 degrades, locate the onset; (c) if `ans_w5` k = 5 is flat and
k = 6 jumps, the h5·1337 exception is the context boundary.

P0.5c must be registered before its rows are generated, with its own fresh seed.

**Outcome (2026-11-16, `P05C_RESULT.md`):** it ran on seed 20261120 with the
registered cells. (a) `lead_zero` at k = 5 emits 1-character outputs 0–1/600 —
**P0.5's collapse was the cap**. (b) `ans_w6` at k = 5 emits 4-character outputs
600/600 on all six — **the k = 6 two-character collapse was the cap**, and k = 4
vs k = 5 damage is flat. (c) `ans_w5` at k = 5 on h5·1337 is **+96.1**, not flat —
**this prediction was wrong**: the jump is not the context boundary. P4 FAIL,
P5 FAIL (2/4), P1/P2/P3 PASS.

## 10. Artifacts and reproduce

| Artifact | Path |
|---|---|
| Pre-registration + A1–A3 | `P05B_PREREG.json` |
| Rows (fresh, audit PASS) | `data/p05b_geom` (seed 20261119) |
| Generator | `data/gen_p05b.py` |
| Evaluator | `eval/p05b_eval.py` |
| Runner | `scripts/run_p05b_eval.py` |
| Raw results (6 × 14 cells) | `runs/p05b_eval/*.json` |
| Analysis | `runs/p05b_analysis.json` |
| Detail / failure modes | `scripts/p05b_analyze.py`, `scripts/p05b_detail.py`, `scripts/p05b_prefix.py` |
| **M4 headroom audit** | `scripts/context_audit.py` (finds the void cell and the P0.5 overflow) |

```powershell
cd X:\Ai\df_lite
python data/gen_p05b.py --out_dir data/p05b_geom --seed 20261119
python scripts/run_p05b_eval.py
python scripts/p05b_analyze.py --eval_dir runs/p05b_eval --out runs/p05b_analysis.json
python scripts/p05b_detail.py
python scripts/p05b_prefix.py
python scripts/context_audit.py
```

**Seeds burned:** 20261119 (P0.5b rows). Prior burns stand: 1337, 7331, 4242,
987654, 121212, 31337, 31338, 20261117, 20261118.
