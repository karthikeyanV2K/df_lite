# P3_AUDIT.md — five-agent post-hoc audit and the full completion → evaluation flow

**Date:** 2026-11-19 · **Scope:** everything that produced `P3_RESULT.md`, from pinned
inputs to scored read · **Method:** five independent agents (prereg-vs-executed,
trainer/dose, read-path scoring, stats/document, flow map), each read-only, followed by
hand re-verification of every material claim before anything was written into the
record. Agents ran on free models; two completed 2026-11-18, three 2026-11-19.

**Bottom line:** every registered verdict (P1 FAIL, P2 FAIL, P3 PASS, P4 FAIL,
P5 PASS, M1 no-kill, M6 PASS, R0 accepted) is **numerically correct for the
checkpoints that were executed** — every rate, CI, p-value and delta recomputes
exactly from the raw predictions. The audit found no fatal error. It found one
material experimental defect (the realized dose was not the registered dose, which
confounds P3's causal reading), one false statement in the recorded corrections
(the A5 interpreter explanation), one false claim in A2 (z-loss gradient
equivalence), and a provenance narrative in `P3_RESULT.md` that overclaimed
("every published artefact re-verified"). All are now corrected in
`P3_RESULT.md` §6 (corrections 5–9) and the affected sections.

---

## Part A — Findings register

Severity: **material** = changes what a number *means* or a claim's truth;
**doc** = wrong statement in `P3_RESULT.md`/registration, verdict unchanged;
**infra** = tooling weakness. "Verified" = re-checked by hand (not just trusted
to an agent).

| # | Finding | Severity | Verdict impact | Verified |
|---|---|---|---|---|
| F1 | **Realized dose ≠ registered dose.** Replay was exactly 24,576 tok/step on all 201 logged steps of all 4 arms, but task tokens come from a 32-row probe with row-rounded batching, so **no step hit 32,768**: d1 mean total 32,668–32,671 (75.22 % replay), d0 33,360–33,364 (73.66 %). d0 got **+2.1 % total / +8.6 % task supervision per step** over d1. | material | P3's `d0 > d1` is real for these checkpoints but **dose-confounded**; P1/P2/P4 margins too large to move | ✔ (two agents independently; logs `task_tok`/`replay_tok`; `train/cpt_bpe.py:325–347`) |
| F2 | **A5's interpreter explanation is false.** Registered command re-run under local CPython **3.14.0** reproduces `data/p3_common` **17/17 byte-for-byte**; 3.13.13 does too. "3.13 yes / 3.14 no / stream changed" is wrong. Kaggle runs 3.13.16. True in-kernel cause of the original 17/17 MISMATCH gate failure is **undetermined** (failed gate cells overwritten; no failed-kernel log retained). | material (record) | none — shipped bytes are the registered bytes; fix sound | ✔ (hand re-run 2026-11-19, 17/17) |
| F3 | **z-loss is not a position-mean over the union; A2's "exact gradient" claim is false.** Task z term ×(answer/step tokens) over prompt+answer positions vs replay z ×(replay/step tokens) over answer positions ⇒ task positions ~0.55×, replay ~1.37× intended per-position weight. | material (objective) | none — common-mode, weight 1e-4 | ✔ (`cpt_bpe.py:194–202, 378–410`; `keep` marks all real positions) |
| F4 | **0.76 % of training rows supervise a cross-boundary token.** First supervised target is `"\n"+word` (e.g. `"\nth"`), not the token inference would see: 383/50,000 d1, 378/50,000 d0 rows. | material (minor) | none — <1 % of rows | ✔ (hand re-check on regenerated rows: 383/378 exact) |
| F5 | **"Every published artefact re-verified" overclaimed.** 7/7 + 8/8 JSON/log files verified, but the 4 arm checkpoints (174,922,935 B each) were **never downloaded**, and 3 published files/session (tokenizer, manifest, kernel log) are outside the manifest. | doc | none — no scored number depends on ckpt bytes | ✔ (manifests; fetch log "2 not downloaded" per session) |
| F6 | **Wall time 13,091 s is main d0's, not the phase's.** Per-arm: main d1 12,592 s, main d0 13,091 s, acc1 d1 12,901 s, acc1 d0 14,234 s. | doc | none | ✔ (kernel-log timestamps) |
| F7 | **"\|ID−D\| ≤ 0.02 across the length axis" false.** Maxima 0.034/0.086/0.048/0.076 (all at length 7). At L\*=8 the registered gap test (≤ 0.10) holds. | doc | none | ✔ (recomputed from analysis table) |
| F8 | **Termination loss is d0-sized, not phase-wide.** Prefix−exact at L8: d0 +.092/+.104, d1 +.055/+.057. | doc | none | ✔ (two agents + prior post-hoc run) |
| F9 | **"No instruction semantics" overstated; chance floor undisclosed.** ctrl_copy reversal 0.28–0.31 carries a computable chance floor **0.116** (length-balanced cell: 87 len-2 lists at 1/2, 69 len-3 at 1/6, …); excess +0.164–0.190. And `ctrl_sort` reversal 0.002 ⇒ the model is not blind to the verb. P4's registered FAIL stands (raw bar ≤ 0.20; CIs wholly above). | doc (material for interpretation) | none | ✔ (recomputed floor 0.1164; composition 87/69/59/76/73/76/60) |
| F10 | **M0 estimators conflated.** 3.533970 = CPT estimator (20 × 1,024-token windows, seed 12345, CE only), measured pre-CPT in both sessions. 3.515705 = Phase-2 estimator (20 batches of 64, seed 1337, z-loss included), never re-measured. Registration's "same windows" wording for 3.5157 is false. | doc | P5/M6 unaffected (same estimator pre and post) | ✔ (`base_english.json`, `cpt_bpe.py:221–237`, `pretrain.py:200–212`) |
| F11 | **"Sessions behaviourally identical" overclaimed.** Evidence is one identical scalar (3.533970); layouts differ (direct vs relay). | doc | none | ✔ |
| F12 | **fetch exit code 1 = PowerShell artifact; fetch is non-fatal by design.** Python exited 0 (analyzer output written 79 ms before shell completion; tqdm stderr merged into pipeline by the wrapper). Worse: `fetch_p3_outputs.py` treats hash mismatch and missing files as **non-fatal** (prints, exits 0) — its exit code was never an integrity signal. | infra | none (verification was real, done by output inspection + recomputation) | ✔ (agent recovered the original run output from session logs; code path read) |
| F13 | **R0 `cell_ok` compares exact rates, not rows** (≤ 0.03 = ≤ 3 rows), so a heterogeneous read could in principle pass the registered rule. Observed agreement was 1,600/1,600 rows — far stronger than the rule — so moot here. | infra | none | ✔ (`p3_analyze.py:271–289`; A3 rule as registered) |
| F14 | **Base checkpoint carries no tokenizer sha** (`pretrain.py` save omits the key), so the evaluator's tokenizer check is silently skipped for the base model. Mitigated by file-level pins (base ckpt sha, same vocab/merges, vocab_size match, identical M0 in both sessions). | infra | none | ✔ |
| F15 | Family "sd" is the population estimator (n divisor); sample sd would be .00707/.00495. | doc (cosmetic) | none | ✔ |
| F16 | "no warnings" true for the 4 training logs; kernel logs contain 5 framework warnings (nbformat/ipykernel/mistune). | doc (cosmetic) | none | ✔ |
| F17 | Cosmetic: "~3.7× below threshold" (actual 3.5–4.1×), "~6–7 points per word" (per-step drops 2.6–9.4, mean 6.7), quoted prediction rendered with " / " for a literal newline, "500 MB checkpoints" (arm ckpts are ~175 MB; the 524,777,857-B file is the base *input*), "16 cells × 500 rows" reads as 18 cells (14 length + 2 control = 16), tok/s step-0 line was roughly correct (1-step denominator). | doc (cosmetic) | none | ✔ |

### What the audit confirmed as correct (the positive assurance)

- **Statistics:** Wilson CIs, exact two-sided McNemar (orientation: b = first
  argument), pooled L8 = 500 D + 500 ID, verdict logic matches
  `P3_PREREG.json:93–121` exactly, including P4's conjunction and "both seeds".
- **Independent recomputation:** all five models' L8 pooled rates recompute
  exactly from the stored per-row predictions vs local golds (base 0/1,000;
  d1 195/205; d0 322/329 per 1,000), all 48 model×cell counts match, R0
  1,600/1,600 rows identical, prefix diagnostics reproduce (0.250/0.262/0.414/0.433).
- **Read integrity:** first 500 rows in file order, greedy argmax, batch 16,
  max_new 40, length-bucketed batches (no padding, no cross-row coupling —
  only float nondeterminism on near-ties), stop token stripped, gold from the
  same rows the prompts came from, train/test word overlap 0.
- **Provenance:** all 5 input hashes and all 17 read-set hashes verified;
  tokenizer repair (`fix_tokenizer_decode.py`) reproduces the registered
  465,222-B file byte-for-byte; arm checkpoints carry config/step/tokenizer-sha
  and the evaluator verified them in-kernel (base excepted, F14).
- **Training:** 4/4 arms exactly 5,000 steps (0→4,999, 11 metric rows, no
  NaN/warning), seeds correctly partitioned (CPT 777001/777002 seed torch,
  numpy, replay RNG, task order; data seeds 777011/777012 separate), replay
  from `train.bin` only, answer span supervised with no dropped answer tokens,
  seed 777003 correctly not run (P1 failed).

---

## Part B — Full flow: inputs → completion → evaluation

Thirteen stages. Every arrow is a file or a hash check; every gate had to pass
before the next stage ran.

```
LOCAL PHASE-2 ARTEFACTS
  tokenizer.json (repaired) · train.bin 4,000,000,000 B · val.bin · meta.json
  base ckpt lm44m_s1_ckpt.pt 524,777,857 B
        │
        ▼
[1] PIN INPUTS — scripts/hash_p3_inputs.py
    reads the five files → data/p3_input_hashes.json (path→size→sha256)
    gate: all five hashes present and stable
        │
        ▼
[2] RELAY (A3/A4) — scripts/build_p3_relay_notebook.py → kaggle/push_p3_relay
    !kaggle kernels push  (CPU-only, karthikeyanv2k/lm44m-relay)
    in-kernel: attach the two private Phase-2 kernels, copy
      relay/pretrain_data/{tokenizer,train,val,meta}.json… + relay/base/ckpt
    gate: every copied file sha256 == data/p3_input_hashes.json, else refuse
    (main account trains DIRECT from the private kernels instead — A4 —
     so the relay exists to let the second account read the inputs at all)
        │
        ▼
[3] FREEZE THE READ SET — data/gen_p3_reverse.py --mode read … → data/p3_common/
    14 length cells × 1,000 rows + 2 control cells × 500, seeds
    20261203 / 777099 → kaggle/push_p3_common (flat names + manifest.json)
    !kaggle datasets create  → public karthikeyanv2k/p3-common
    gate: 17/17 sha256 in kaggle/push_p3_common/manifest.json
        │
        ▼
[4] BUILD ARM KERNELS — scripts/build_p3_kaggle_notebook.py --owner main|acc1
    embeds the 7 source files, the hash table, the read-set verifier, the
    trainer command and the evaluator command into p3_arms.ipynb
    main   → karthikeyanv2k/p3-arms-main  (direct layout, A4)
    acc1   → family-acc1/p3-arms-acc1   (relay layout, A3)
        │
        ▼
[5] PUSH — !kaggle kernels push  (both accounts, concurrently)
        │
        ▼
[6] IN-KERNEL GATES (before any training step)
    G1 unique inputs found (glob, exactly one match each)
    G2 all 5 input hashes == data/p3_input_hashes.json      (A4)
    G3 curricula generated in-kernel (seeds 777011 / 777012)
    G4 read set mounted from dataset karthikeyanv2k/p3-common
    G5 all 17 read-set hashes == pinned table               (A5)
    G6 M0 = base English loss 3.533970 from the base ckpt
       (20 windows, seed 12345) → runs/base_english.json
        │
        ▼
[7] TRAIN — train/cpt_bpe.py, 2 arms per session, one arm per T4
    d1@777001 (main GPU0) · d0@777001 (main GPU1)
    d1@777002 (acc1 GPU0) · d0@777002 (acc1 GPU1)
    5,000 steps · 24×1,024 replay windows + row-rounded task rows
    logs runs/p3_{arm}.log, metrics runs/p3_{arm}_cpt_s{seed}/metrics.json
        │
        ▼
[8] IN-SESSION READ — eval/p3_eval.py on the session's OWN checkpoints
    16 cells × first 500 rows, greedy, batch 16, max_new 40, stop_id 1
    acc1 additionally: base_r0 = base ckpt on first 100 rows/cell (R0, A3)
    → runs/p3_eval/{main.json | acc1.json, base_r0.json}
        │
        ▼
[9] MANIFEST — runs/artefact_manifest.json (name→size→sha256 of everything
    published), then the kernel exits rc=0
        │
        ▼
[10] COMPLETION POLL — !kaggle kernels status <slug> every ~3 min per session
     main COMPLETE 18:44 · acc1 COMPLETE 19:15 (2026-11-18)
        │
        ▼
[11] FETCH — scripts/fetch_p3_outputs.py
     !kaggle kernels output … --file-pattern "\.(json|log)$"
     (downloads JSON/log ONLY — checkpoints deliberately skipped)
     verifies each downloaded file against the manifest; prints per-file OK
     gate: 0 mismatches, 7/7 + 8/8     (NB: mismatches are non-fatal, F12)
        │
        ▼
[12] ANALYZE — scripts/p3_analyze.py → runs/p3_analysis.json
     Wilson CIs · exact McNemar · pooled L8 · family mean/sd · P1–P5/M1/M6
     verdicts vs registered thresholds · R0 rule · post-hoc prefix/length
        │
        ▼
[13] RESULT — P3_RESULT.md (human-written from the analysis JSON), then this
     audit. One-shot read: nothing was re-generated, re-decoded or re-run.
```

### The exact re-run sequence (PowerShell)

```powershell
# tokens: ~/.kaggle/access_token (karthikeyanv2k), ~/.kaggle/access_token.acc1 (family-acc1)
cd X:\Ai\df_lite
python scripts/hash_p3_inputs.py                                  # [1]
# [2] relay — only needed for the acc1 account to see the inputs
python scripts/build_p3_relay_notebook.py --out_dir kaggle/push_p3_relay
$env:KAGGLE_API_TOKEN=(Get-Content $env:USERPROFILE\.kaggle\access_token -Raw).Trim()
kaggle kernels push -p kaggle\push_p3_relay                       # CPU-only
kaggle kernels status karthikeyanv2k/lm44m-relay                  # wait COMPLETE
# [3] freeze + publish the read set
python scripts/stage_p3_common_dataset.py --out_dir kaggle\push_p3_common
kaggle datasets create -p kaggle\push_p3_common                   # p3-common
# [4]+[5] build and push both arm kernels
python scripts/build_p3_kaggle_notebook.py --owner main --kernel_id karthikeyanv2k/p3-arms-main --arms d1:777001,d0:777001 --read-base --out_dir kaggle/push_p3_main
python scripts/build_p3_kaggle_notebook.py --owner acc1 --kernel_id family-acc1/p3-arms-acc1 --arms d1:777002,d0:777002 --r0 --out_dir kaggle/push_p3_acc1
kaggle kernels push -p kaggle\push_p3_main
$env:KAGGLE_API_TOKEN=(Get-Content $env:USERPROFILE\.kaggle\access_token.acc1 -Raw).Trim()
kaggle kernels push -p kaggle\push_p3_acc1
# [10] poll both to COMPLETE (main ~4.3 h, acc1 ~4.5 h)
# [11]+[12]
$env:KAGGLE_API_TOKEN=(Get-Content $env:USERPROFILE\.kaggle\access_token -Raw).Trim()
python scripts/fetch_p3_outputs.py
python scripts/p3_analyze.py
```

### Published layout (what [11] downloads and what it skips)

```
kaggle/out_p3_main/dflite/
  pretrain_data/tokenizer.json        (mounted input copy — NOT in manifest)
  runs/p3_d1_s777001.log  p3_d0_s777001.log
  runs/p3_{d1,d0}_cpt_s777001/{metrics.json, ckpt.pt}   ← ckpt NOT downloaded
  runs/base_english.json  runs/run_meta.json
  runs/p3_eval/main.json
  runs/artefact_manifest.json         (the manifest itself)
kaggle/out_p3_acc1/dflite/            same + runs/p3_eval/{acc1.json, base_r0.json}
```

`--file-pattern "\.(json|log)$"` fetches 7 files (main) / 8 (acc1); the four
~175 MB `ckpt.pt` files are skipped by design (F5).

### Join keys

`data/p3_input_hashes.json` (5 hashes) → verified in-kernel by [6]-G2 and by the
relay. `kaggle/push_p3_common/manifest.json` (17 hashes) → verified in-kernel by
[6]-G5; the same hashes are pinned inside the pushed notebooks. Each kernel's
`runs/artefact_manifest.json` (9–10 entries) → checked by [11]. The evaluator's
`tokenizer sha256 == ckpt.tokenizer.sha256` check joins `26b1f9c6…` across
train and read.

### Not automated (reproducibility risks)

1. **Polling and the go/no-go between stages are human** — nothing watches for a
   kernel ERROR and aborts the pipeline.
2. **The A3→A5 failure chain left no artefact**: the failed regeneration kernels
   were overwritten, so the cause of the original 17/17 MISMATCH is unknowable
   from the repo (F2). Failed kernels should be kept (or their logs saved).
3. **Curricula and the 7 source files are not hash-pinned** in
   `p3_input_hashes.json` — the notebooks embed them, but nothing pins the
   embedding against a later edit.
4. `fetch_p3_outputs.py` is non-fatal on mismatch/missing (F12) and checks only
   the manifest's own list; a corrupted-but-downloaded file outside the manifest
   would pass silently.
5. Checkpoints are never fetched, so a local re-run of the evaluator from
   artefacts alone is impossible (F5) — an intentional quota trade-off, but it
   should be stated wherever "re-verified" appears.
6. Dataset creation (`p3-common`) and any kernel deletion are manual CLI steps.

---

## Part C — Corrections applied to P3_RESULT.md (this audit)

1. Headline + §4 P3: dose-confound caveat added (F1). Verdict table P3 marked **PASSᵈ**.
2. §2: per-arm wall times (F6); artefact-verification claim scoped to JSON/log files
   with the checkpoint exclusion stated (F5); "behaviourally identical" softened (F11);
   "no warnings" scoped to training logs (F16).
3. §4 P4: chance floor 0.116 + excess-over-chance + ctrl_sort discrimination added (F9).
4. §5(a)/(c) and §8: termination loss d0-sized (F8); length-axis gap maxima .034–.086 (F7).
5. §6: correction 1 rewritten — A5's interpreter explanation declared false with the
   17/17 3.14.0 re-run as evidence (F2); new corrections 5–9 (dose, z-loss,
   cross-boundary token, M0 estimators, fetch exit code).
6. §7: "No instruction semantics" → "No robust instruction semantics" (F9).

## Part D — If anything re-runs, fix first

1. **Dose:** replace the 32-row probe + row rounding with token-budget batching
   (pack task rows to exactly 8,192 tokens, or report and register the realized
   dose). This is the only change that would make a future d0-vs-d1 a clean
   curriculum comparison.
2. **z-loss:** compute the z term as a position-mean over the union (sum over
   kept positions / total kept positions), or register the current weighting.
3. **Stop token:** the newline ends the answer span in training but multi-char
   tokens containing `\n` (217 of them) don't stop generation — either add all
   `\n`-containing tokens to the stop set or supervise harder termination.
4. **fetch script:** make hash mismatch and missing required files exit non-zero;
   verify unmanifested downloads too.
5. **Pin everything:** add curricula + source files to the hash table; retain
   failed-kernel logs.
6. **R0 rule:** if a future read depends on it, compare row strings, not rates.
