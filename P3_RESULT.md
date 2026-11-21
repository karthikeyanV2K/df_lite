# P3_RESULT.md — Phase 3: does continued pretraining install a length-agnostic reversal rule?

**Executed:** 2026-11-18 · **Registration:** `P3_PREREG.json` (A1–A5)
**Read:** one shot, 16 cells × 500 rows, greedy, batch 16, `max_new` 40, T4 ×2 per session
**Kernels:** `karthikeyanv2k/p3-arms-main` (COMPLETE), `family-acc1/p3-arms-acc1` (COMPLETE)
**Post-audit:** five-agent audit 2026-11-19, consolidated in `P3_AUDIT.md`; corrections 5–9 and the dose/z-loss caveats below come from it.

---

## 0. Verdict summary

| Prediction | Registered threshold | Result | Verdict |
|---|---|---|---|
| **P1** d1 length axis | d1 L*=8 ≥ **0.80** on both seeds | 0.195, 0.205 | **FAIL** |
| **P2** d0 ceiling | d0 L*=8 ≥ **0.90** on both seeds | 0.322, 0.329 | **FAIL** |
| **P3** ordering | d2 < d1 < d0 on both seeds | 0.000 < 0.200 < 0.326 | **PASS**ᵈ |
| **P4** controls | \|ID−D\| ≤ 0.10 **and** copy-reversed ≤ 0.20 | gap 0.006–0.030 ✔, copy-rev 0.280–0.306 ✘ | **FAIL** |
| **P5** retention | Δ English val loss ≤ **+0.05** nats, every arm | −0.0135 to −0.0152 | **PASS** |
| **M1** prior confound | kill if base L*=8 ≥ 0.50 | base 0.000 [0.000, 0.004] | **no kill** |
| **M6** retention | = P5 | — | **PASS** |
| **R0** session homogeneity | agreement ≥ 0.99, every cell ±0.03 | 1.000 over 1,600 rows, max cell diff 0.000 | **accepted** |

ᵈ PASS for the executed checkpoints, but dose-confounded — see §6.5.

**Headline: the curriculum installed a real but partial reversal ability, and it is
not the rule that was registered.** Both curricula lift length-8 exact match from
**0.000** (the 44M English base, 0/1,000 rows) to **0.20–0.33**, and `d0 > d1` holds
on both seeds (McNemar p ≈ 3e-26 and 4e-25). But the absolute level is **2.7× short**
of the d0 ceiling and **4× short** of the d1 length-axis threshold, and the copy
control shows the models reverse **28–31 %** of the time when explicitly told to leave
the list **unchanged**. So the installed behaviour tracks *list reordering* far more
than *the requested reordering*, and no claim of a length-agnostic rule is earned.

Two post-audit caveats qualify this without flipping any verdict: the realized dose
was not the registered 32,768 tokens/step — d0 drew ~2.1 % more total supervision per
step than d1 (§6.5) — so the `d0 > d1` ordering is real for the executed checkpoints
but is not a clean equal-dose curriculum comparison; and ~11.6 points of the
copy-control reversal rate is chance (the control cell's short lists), making the
excess over chance +0.16–0.19 — still 8–10× the chance floor, and far above base
(0.000).

---

## 1. What was registered and asked

**Question.** Can the 44M English base be taught, by continued pretraining alone and
with no in-context demonstrations, to reverse a word list whose length it never saw —
and how much reversal was already in its English prior?

**Arms (4).** Curricula over list lengths, 5,000 steps, registered dose 32,768
supervised tokens/step at 75 % FineWeb replay (realized dose drifted; §6.5),
lr 1e-4 cosine, warmup 100, z_loss 1e-4.

- **d1** — lengths 2–7; target length **L\*=8 never shown** (the length-axis arm)
- **d0** — lengths 2–8; **L\*=8 shown** (the ceiling arm)
- seeds **777001** and **777002** per curriculum
- **d2** — the base checkpoint itself (no CPT), the prior-behaviour rung

**Read.** 16 cells: {D, ID} × lengths {2..8}, 500 scored rows each (test words disjoint
from training words), plus `ctrl_copy` (instruction says keep the list unchanged) and
`ctrl_sort` (unrelated instruction, descriptive). Formats: D = `Reverse: w1 … wk`,
ID = `From last to first: w1 … wk`.

---

## 2. Execution record

**Sessions (A3).** Two concurrent sessions, one seed pair each, one arm per T4:

| session | account | arms | GPUs seen | result |
|---|---|---|---|---|
| main | karthikeyanv2k | d1@777001, d0@777001 | `['0','1']`, 2× Tesla T4 | COMPLETE |
| acc1 | family-acc1 | d1@777002, d0@777002 | 2× Tesla T4 | COMPLETE |

`torch 2.11.0+cu130`, `python 3.13.16`, recorded in `runs/run_meta.json` in each
session. Both sessions measured the **same** pre-CPT English loss to 6 decimals
(3.533970) — the registered homogeneity covariate agreed exactly between sessions
(full behavioural identity is not claimed; the sessions differ in input layout).

**Training is complete and clean.** All 4 arms ran step 0 → 4999 with 11 metric rows
each (every 500 steps + last), zero warning/NaN lines in all four training logs,
checkpoints saved (`runs/p3_{d1,d0}_cpt_s{777001,777002}/ckpt.pt`). Per-arm wall
times from kernel-log timestamps: main d1 12,592 s, main d0 13,091 s, acc1 d1
12,901 s, acc1 d0 14,234 s — 2.52–2.85 s/step with two arms sharing the session's
T4 pair.

**Provenance is hash-pinned end to end.**
- All **5 input files** verified in-kernel against `data/p3_input_hashes.json` before
  training: tokenizer `26b1f9c6…`, `train.bin` 4,000,000,000 B `a57430fc…`, `val.bin`
  `85f414dd…`, `meta.json` `3c904cf9…`, base ckpt 524,777,857 B `55b17556…`.
- All **17 read-set files** verified against the pinned table before training.
- The published JSON/log artefacts re-verified locally against each kernel's own
  `artefact_manifest.json`: **7/7 (main) and 8/8 (acc1), 0 mismatches**. The four arm
  checkpoints (174,922,935 B each) are hash-pinned in the manifests but were **not**
  downloaded, so their hashes were not re-verified locally; three published files
  per session (the repaired tokenizer, the manifest itself, the kernel log) sit
  outside the manifest.

**The read is homogeneous (R0, A3).** acc1 re-read the base checkpoint on the first
100 rows of all 16 cells (1,600 generations) and it agreed with main's base read on
**1,600/1,600 rows**; every cell's exact rate differed by **0.000**. The distributed
read is accepted on the pre-registered rule; no central re-read was needed.

---

## 3. The read (exact match, 500 rows/cell, greedy)

Base = the 44M English checkpoint (step 45,000). `cp` = copy-instruction cell exact;
`rev` = its reversed rate; `srt` = unrelated-instruction cell.

| model | 2 | 3 | 4 | 5 | 6 | 7 | **8** | L8 pooled [95 % CI] | cp | rev | srt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **D format** | | | | | | | | | | | |
| base | .000 | .000 | .000 | .000 | .000 | .000 | .000 | .000 [.000,.004] | .010 | .000 | .002 |
| d1 s777001 | .586 | .540 | .488 | .440 | .420 | .328 | **.204** | .195 [.172,.221] | .000 | .280 | .002 |
| d1 s777002 | .592 | .548 | .490 | .454 | .424 | .324 | **.220** | .205 [.181,.231] | .000 | .294 | .002 |
| d0 s777001 | .588 | .544 | .498 | .458 | .434 | .358 | **.318** | .322 [.294,.352] | .000 | .288 | .002 |
| d0 s777002 | .596 | .564 | .488 | .452 | .428 | .338 | **.332** | .329 [.301,.359] | .000 | .306 | .002 |
| **ID format** | | | | | | | | | | | |
| base | .000 | .000 | .000 | .000 | .000 | .000 | .000 | — | — | — | — |
| d1 s777001 | .606 | .536 | .486 | .458 | .416 | .362 | **.186** | — | — | — | — |
| d1 s777002 | .612 | .538 | .494 | .474 | .424 | .410 | **.190** | — | — | — | — |
| d0 s777001 | .620 | .554 | .480 | .456 | .410 | .406 | **.326** | — | — | — | — |
| d0 s777002 | .630 | .550 | .488 | .466 | .412 | .414 | **.326** | — | — | — | — |

L8 pooled = D+ID, 1,000 rows. Family means on L8: **d1 0.200 (sd 0.005)**,
**d0 0.326 (sd 0.004)**.

---

## 4. The registered predictions

### P1_d1_length_axis — **FAIL**
Threshold: d1 ≥ 0.80 on L\*=8 (never-shown length 8), both seeds.
Got **0.195 [0.172, 0.221]** and **0.205 [0.181, 0.231]**. The interval is ~3.7×
below the threshold; this is not a power problem, it is a different outcome.
The d1 model *does* reverse length 8 far above base (0 vs 195–205 per 1,000;
McNemar p ≈ 4e-59, 4e-62), so some transfer across the unshown length exists — but
it fails the registered bar by a wide margin.

### P2_d0_ceiling — **FAIL**
Threshold: d0 ≥ 0.90, both seeds. Got **0.322 [0.294, 0.352]** and
**0.329 [0.301, 0.359]**. Even with length 8 **in** the curriculum the model
reaches only one third of the ceiling.

### P3_ordering — **PASS**
d2 < d1 < d0 on both seeds: 0.000 < 0.195/0.205 < 0.322/0.329. Paired exact
McNemar d0 vs d1: b=144, c=17, **p = 3.0e-26** (seed 777001) and b=142, c=18,
**p = 4.3e-25** (seed 777002). The length-8-in-curriculum advantage is real and
seed-stable; it is just small in absolute terms. **Dose caveat (post-audit):** the
realized task dose was unequal — d0 drew ~8,786 task tokens/step against d1's
~8,094 (+8.6 % task, +2.1 % total; replay exactly 24,576 every step) — so the
ordering holds for the executed checkpoints but is not a clean equal-dose
curriculum effect (§6.5).

### P4_controls — **FAIL**
Conjunctive criterion.

- *Surface independence* **holds**: |ID−D| at L\*=8 is 0.018, 0.030, 0.008, 0.006
  across the four arms — all ≤ 0.10. Calling the task indirectly costs almost nothing.
- *Wrong-instruction control* **fails**: on `ctrl_copy` (instruction: keep the order
  unchanged) the arms reverse **28.0 %, 29.4 %, 28.8 %, 30.6 %** of lists, against a
  0.20 bar, and produce an exactly-correct copy **0.000** of the time. The base model
  reversed 0.000 and copied 0.010.

This is the sharpest finding of the phase: the models did not learn "reverse when
asked"; they learned "reorder the list", with the instruction supplying only a weak
cue. Combined with the 0.000 copy accuracy, the behaviour is better described as a
**list-permutation prior conditioned on the presence of a list**, not an instruction
semantics.

Two post-audit qualifiers, neither changing the FAIL. (i) The control cell is
length-balanced, so emitting the exact reverse by chance has a computable floor:
87 two-word lists at 1/2 each, 69 three-word at 1/6, … give **E[1/k!] = 0.116** —
the excess over chance is +0.164 to +0.190, still ~2–2.6× the floor and far above
base (0.000); and conditioned on emitting a word-permutation at all, the arms
reverse 140–153 out of 140–153 and copy **0**. (ii) The models are not blind to the
verb: `ctrl_sort` reversal is 0.002 everywhere against 0.28–0.31 under the copy
instruction. Instruction content has *some* effect — it is just far too weak, and
pointed the wrong way: the instruction that says "keep the order" triggers
reordering about a third of the time.

### P5_retention / M6 — **PASS**
Pre-CPT English val loss 3.533970 (measured from the base checkpoint itself, seed
12345, 20 fixed windows, in both sessions). Post-CPT: 3.5204, 3.5188, 3.5205, 3.5188.
Deltas **−0.0136, −0.0152, −0.0135, −0.0152** nats — English slightly *improved*, no
replay-forgetting. Threshold was ≤ +0.05.

### M1_prior_confound — **no kill**
Base L\*=8 = **0.000** (0/1,000 pooled; CI upper bound 0.004), base D-len2 = 0.000,
base `ctrl_copy` = 0.010, base `ctrl_sort` = 0.002. The 44M English base cannot do
this task at all, so **none** of the arm performance is inherited reversal ability.
This is the clean version of the Phase-3 control: the whole effect is trained.

---

## 5. Post-hoc diagnostics (NOT registered, descriptive only)

These do not change any verdict above. They identify *where* the models fail, because
"can't reverse" and "can't stop" are different problems.

**(a) The models often reverse correctly and then keep talking.** Scoring
"gold answer is a prefix of the prediction" instead of exact equality:

| model | L8 exact | L8 gold-prefix | gap |
|---|---|---|---|
| d1 s777001 | .195 | .250 | +.055 |
| d1 s777002 | .205 | .262 | +.057 |
| d0 s777001 | .322 | .414 | +.092 |
| d0 s777002 | .329 | .433 | +.104 |
| base | .000 | .000 | .000 |

So **9–10 exact-match points at length 8 are lost in the d0 arms** (+.092, +.104)
and ~5.5–5.7 in the d1 arms (+.055, +.057) to failure to emit the newline stop, not
to wrong ordering. Example (`d0 s777001`, D-len8): gold
`stork teach pollen measure badge sip ram taste`, predicted
`stork teach pollen measure badge sip ram taste / sip sell sip sip sip ram taste ato`
— the reversal is right, the termination is not. The registered exact-match numbers
stand as scored; this is a mechanistic note.

**(b) The length gradient is smooth and steep.** d0 (seed 777001, D format),
gold-prefix rate by length: 2 → **.816**, 3 → .722, 4 → .696, 5 → .648, 6 → .578,
7 → .502, 8 → **.416**. Even at length 2 — swapping two words — the model is right
about 4 times in 5, and every extra word costs ~6–7 points. That is the signature of a
capacity/one-pass limit on list length, not of a rule that generalises.

**(c) The indirect format works.** ID ≈ D at L\*=8 (|gap| 0.006–0.030); across the
length axis the per-length gap peaks at length 7 (.034/.086/.048/.076 per arm), so
the failure is not about surface wording.

---

## 6. Corrections to the record

1. **Read-set delivery (A5) — and a false explanation, corrected.** A3 required
   in-kernel regeneration; both arm kernels stopped at the gate with 17/17 files
   present, correctly named and all different. The explanation written at the time —
   "CPython 3.13 reproduces the set, 3.14 does not; the `random.Random` stream
   changed between 3.13 and 3.14" — is **false**: re-running the registered command
   (`--mode read --n_per_cell 1000 --n_control 500 --seed 20261203 --control_seed
   777099`) under local CPython **3.14.0** reproduces all 17 files byte-for-byte
   (17/17), and 3.13.13 does too. The true in-kernel cause is **undetermined**: the
   failed gate cells were overwritten by the A5-era kernels and no failed-kernel log
   was retained. The fix itself (ship the frozen set as `karthikeyanv2k/p3-common`,
   verify 17/17 hashes in-kernel before training) is sound and ran as described; the
   scored bytes are the registered bytes. Kaggle runs CPython **3.13.16** (3.13.13 is
   the local verification interpreter). No row, seed, cell or threshold changed.
2. **Tokenizer decoder.** The Phase-2 kernel wrote `tokenizer.json` with
   `decoder: null` (952,636 B), which makes `decode()` join tokens with spaces and
   would have scored every read near 0. The registered tokenizer is the same
   vocab/merges with an empty `Sequence` decoder (465,222 B, `26b1f9c6…`); the repair
   is the repo's `scripts/fix_tokenizer_decode.py` and it reproduces the registered
   file exactly. The raw kernel file is kept for provenance.
3. **The `tok/s` field in `train/cpt_bpe.py` is wrong by the log interval.** It prints
   per-step tokens over a 25-step elapsed time (~524 instead of ~12,500). Confirmed
   against kernel timestamps (13,091 s / 5,000 steps = 2.62 s/step, main d0). The
   step-0 line used a one-step denominator and was roughly correct; the last line
   spans 24 steps. Cosmetic; it affected no computation, but it should not be quoted
   as throughput.
4. **My own ETA was wrong, twice.** First estimate ignored batch padding; the
   measured multiplier is 1.9–2.0× supervised tokens. Revised to 19:00–20:00, actual
   completion 19:13. Recorded rather than quietly dropped.
5. **The realized dose was not the registered dose (post-audit).** Registered:
   32,768 supervised tokens/step, 75 % replay by tokens. Executed: replay was
   exactly 24,576 tokens on every logged step, but task tokens come from a 32-row
   probe with row-rounded batching, so **no step hit 32,768**: d1 averaged
   32,668–32,671 total tokens/step (75.22 % replay), d0 33,360–33,364 (73.66 %).
   d0 received **+2.1 % total / +8.6 % task supervision per step** over d1. The P1,
   P2 and P4 margins are far too large for this to move; P3's `d0 > d1` is real for
   these checkpoints but dose-confounded.
6. **The z-loss is not a position-mean over the union; A2's exact-gradient claim is
   false.** In `train/cpt_bpe.py`, the task term multiplies the z-loss by
   (answer tokens)/(step tokens) while averaging it over all real (prompt+answer)
   positions, and replay multiplies by (replay tokens)/(step tokens) over answer
   positions only. Task positions therefore receive ~0.55× and replay positions
   ~1.37× the intended per-position z-weight. Common-mode across arms at weight
   1e-4 — no verdict changes — but the trained objective is not exactly the
   registered one.
7. **0.76 % of training rows supervise a cross-boundary token.** Where BPE fuses
   the prompt's trailing newline into the first answer word, the first supervised
   target is `"\n"+word` (e.g. `"\nth"` for "thread"), not the token inference
   would present after encoding the prompt alone: 383/50,000 d1 rows, 378/50,000
   d0 rows (regenerated with the registered seeds and re-checked). A train/decode
   mismatch on <1 % of rows; no verdict changes.
8. **M0 estimators were conflated.** The pre-CPT covariate 3.533970 is the CPT
   estimator (20 single 1,024-token windows of val.bin, seed 12345, CE only),
   measured from the base checkpoint before training in both sessions. The Phase-2
   headline 3.515705 is a different estimator (20 batches of 64, seed 1337, z-loss
   included) and was not re-measured; the registration's "re-measured with the SAME
   windows" wording for 3.5157 was wrong. P5/M6 are unaffected — pre and post use
   the same CPT estimator.
9. **The fetch script's exit code 1 was a PowerShell artifact — and its verdicts
   were never an integrity signal.** The 2026-11-18 run's exit 1 came from the
   shell wrapper merging tqdm's stderr into the pipeline, not from any failure
   (the Python script exited 0; the analyzer wrote its output 79 ms before the
   shell reported completion). Structurally, `scripts/fetch_p3_outputs.py` treats
   hash mismatches and missing files as **non-fatal** (it prints them and exits
   0), so a real corruption would also have exited 0. Integrity actually rests on
   the printed per-file verification and the independent recomputation of every
   published number from the raw artefacts.

---

## 7. What is not claimed

- **No length-agnostic rule.** d1 (length 8 never shown) reaches 0.20, not 0.80.
- **No ceiling behaviour.** d0 (length 8 shown) reaches 0.33, not 0.90.
- **No robust instruction semantics.** The copy control reverses 28–31 % of lists
  that were explicitly to be left alone, and copies exactly 0 % (chance floor 0.116;
  excess +0.16–0.19). Instruction content is not ignored (`ctrl_sort` reversal
  0.002), but it binds far too weakly to gate behaviour.
- **No inheritability from English.** The base scores 0.000 on every task cell; there
  is no prior to inherit.
- **No claim that the curriculum failed to do anything.** It did: 0.000 → 0.20–0.33,
  seed-stable, with d0 > d1 at p ≈ 1e-25 and no English forgetting. It installed a
  partial, length-limited reordering prior.

---

## 8. Next decision

Phase 3's registered question is **answered no** at the thresholds it set. The
interesting residue is the two independent failure modes, and they imply different
next experiments:

1. **Termination.** ~0.09–0.10 of length-8 exact match (d0 arms; ~0.055 for d1) is
   thrown away by not emitting the stop newline. That is a supervised-span/training-signal issue, cheap to test,
   and it does not touch the reversal claim.
2. **Length capacity.** The monotone gradient (0.82 at length 2 → 0.42 at length 8,
   prefix-scored) suggests the model runs out of *something* per extra word — depth,
   or one-pass copy budget. A length-4-only curriculum read at lengths 5–8 would
   separate "generalises a little" from "runs out of capacity".
3. **Instruction conditioning.** The copy-control leak is the phase's most
   transferable finding: the model binds to the presence of a list, not the verb.
   Any future arm should carry a *paired* control in training (same lists, copy
   instruction) or the read cannot distinguish instruction-following from a
   permutation prior.

No arm is retrained from this read; the registered numbers are final.
