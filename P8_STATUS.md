# P8 STATUS — the 126M craft model's continuation to the end of the corpus

**One line:** P8 resumed the 126M craft checkpoint at step 45,000, trained
it to step **61,035** = 1,999,994,880 tokens = **99.9997%** of the 2B-token
corpus, and was measured. **THE RUN IS COMPLETE — the verdict is in
`P8_RESULT.md`** (improvement +0.021 nats, 9× below prediction; restart
neutral at the endpoint; attribution UNRESOLVED; P8's causal claim not
reinstated). This file keeps the launch, throughput and incident records.

| | |
|---|---|
| kernel | `karthikeyanv2k/p8-craft-continuation` |
| version | **3** (version 2 failed in 9 s — see the launch record below) |
| account | **karthikeyanv2k** (the project owner's own account) |
| machine | NvidiaTeslaT4 ×2, `enableGpu=True`, `enableInternet=True` |
| attached inputs | `karthikeyanv2k/p6-lm44m-pretrain-data`, `karthikeyanv2k/p4-craft-ckpts`, `karthikeyanv2k/p3-common` — **all public** |
| quota before | 13.89 h left of 30; refresh 2026-12-05T00:00:00Z |
| quota now | **11.23 h left** (measured mid-session); the three family accounts each have **30.00 h, never used** |
| monitor | `python scripts\p8_monitor.py --arm both` |
| log tail | `python runs\_p8_log.py --times` (add `--arm p8c` for the control) |
| verdict | `python runs\_p8_verdict.py` (after the artefacts arrive) |
| **control arm** | **P8c is ALSO RUNNING** — see §4 |

---

## 1. THE LAUNCH RECORD — three attempts, two of them cheap failures

| attempt | version | what happened | cost |
|---|---|---|---|
| 1 | 2 | `FileNotFoundError: [Errno 2] No such file or directory: 'model/gpt.py'` — the builder emitted a **relative** `%%writefile` destination, and a notebook cell's working directory is `/kaggle/working`, not `/kaggle/working/dflite` | **9 s, no GPU time** |
| 2 | 3 | **the fix:** every destination is now `/kaggle/working/dflite/<path>`, and `runs/_p8_validate_launch.py` checks it (158 checks) | running |

The first failure is in the record on purpose. It cost nine seconds because
the launch-validation gate compiled every cell and checked every flag
*before* the push — and the fix was one line in the builder plus a new check
in the gate. The rule this project follows: **a gate that reports success
while the thing it guards is wrong is worse than no gate.**

The launch itself is also in the record because it overturned a false claim:
the project had been told for weeks that the kernels API refuses this token
(401) and the run could only be started in a browser. The 401 was
**token-specific**. After the tokens were rotated on 2026-12-02 the kernels
API answers 200 and the kernel was pushed and launched from this machine.
See `KAGGLE_ACCOUNTS.md` for the measured capability map.

---

## 2. THE RUN, AS MEASURED

Everything below is read from the kernel's own log stream
(`api.kaggle.com/v1/kernels.KernelsApiService/GetKernelSessionLogsStream`).

### The resume was correct

```
INPUTS VERIFIED
READ SET OK (17/17 sha256 identical)
RESUMING from step 45000 via .../p4-craft-ckpts
  "step": 45000, "sha256": "e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729"
[r0] resumed at step 45000 (rng restored: True)     <- CONTROL C2
```

`rng restored: True` is the control that makes this P8 and not a different
experiment: the per-rank RNG states were restored, so the data stream
**continues** rather than restarting.

The learning rate at the seam is the registered one:

```
[r0] step  45050/61035 loss 3.3713 lr 1.49e-04
```

1.49e-04 is 1.496044e-04 = **2.493× the 6e-05 floor** — the warm restart the
preregistration anticipated, and the thing gate G7 exists to diagnose.

### Throughput: this instance started ~2–3× slower than P4's, and it is getting faster

| | P4's craft run (Nov) | P8's session (Dec) |
|---|---|---|
| hardware | 2× T4 | 2× T4 |
| trainer file | sha256 `43bafa4f…` | **the same file, byte-identical** |
| command | identical except `--steps 45000` / `61035` | same |
| median throughput | **20,328 tok/s** | **6,478 → 15,687 tok/s and still rising** |

The first measurements were alarming: 6,478 tok/s against a registered cost
estimate of 6.85 GPU-hours, which would have needed 20.8 GPU-hours. The rate
then climbed steadily:

| step | 45,050 | 45,500 | 46,000 | 46,250 | 47,000 | 48,000 | 48,400 | 55,000 | 56,100 |
|---|---|---|---|---|---|---|---|---|---|
| tok/s | 6,478 | 8,866 | 11,110 | 12,114 | 13,745 | 15,388 | 15,687 | 17,544 | **16,943** |

The rate plateaued at **~17,000 tok/s**, about 84% of P4's 20,328 — not the
2–3× slowdown the first hour suggested. P8c's independent session on a
different account plateaued at the same ~17,000–18,300 tok/s, which is a
second measurement of the same instance class rather than a property of this
project's code.

**What was ruled out, and how.** The trainer file is byte-identical to the
one P4 ran (sha256 `43bafa4f5521f44a134881064e5ec267f201ffbd5bab9cc791d44188648945e9`,
compared against P4's own output copy), the command line is identical apart
from `--steps` and `--max_minutes`, and the DDP launcher is identical (two
processes, explicit `RANK`/`WORLD_SIZE`, `CUDA_VISIBLE_DEVICES` per rank,
`OMP_NUM_THREADS=1`). So the code is not the cause. The corpus mount, the
tokenizer and the checkpoint are the same bytes. **What remains is the
instance**: Kaggle's free tier hands out different machines, and this one
started slow and is accelerating.

**Consequence for the plan.** At the ~17,000 tok/s plateau the run reaches
step 61,035 at about **t ≈ 34,000 s**, inside the notebook's 600-minute
(36,000 s) clean stop. It is close, so the continuation path stays armed:
the notebook resumes from a published continuation checkpoint and **skips
the registered read unless the session actually reached the target step**.
A read of an intermediate checkpoint would be a number that is not P8's
result, published under P8's name. That is now impossible by construction,
and the launch gate checks it (163 checks, 0 failed).

### The trajectory so far

| step | trainer eval | note |
|---|---|---|
| 45,000 | 3.247622 | the **pre-seam reference** (the trainer's own series) |
| 46,000 | **3.3027** | +0.0551 vs the pre-seam reference |
| 47,000 | **3.3694** | **+0.1218 — the maximum post-seam excursion** |
| 48,000 | 3.3295 | +0.0819 |
| 51,000 | 3.2611 | +0.0135 |
| 52,000 | 3.3175 | +0.0699 |
| 53,000 | 3.2830 | +0.0354 |
| 54,000 | 3.2939 | +0.0463 |
| 55,000 | 3.2788 | +0.0312 |
| 56,000 | 3.2864 | +0.0388 |

Latest measured position: **step 56,100 at t = 24,468 s**, ~16,943 tok/s.
At that rate the remaining 4,935 steps need ~9,500 s, so training ends at
about **t ≈ 34,000 s — inside the 36,000 s clean stop**, with the read phase
(~45 min) after it and still inside Kaggle's 12 h session cap. The
continuation path stays armed anyway; it is not needed unless the instance
slows down again.

The registered seam-bump threshold is 0.02 nats and the largest post-seam
evaluation so far is **+0.1218** above the pre-seam reference, so **gate G7
will report `RESTART_BUMP`**, and the preregistration's consequence applies:
*the causal claim "more tokens made the model better" is withdrawn until a
constant-floor control arm is run.* The project's quota picture makes that
arm affordable (the three family accounts have 30 h each and have never been
used).

### A measurement that matters for reading G7

The trainer's `val_loss()` draws **fresh random val windows every time it is
called** (`train/pretrain.py`: `val_corpus.batch(args.batch_size, rng)`),
using the *training* RNG. So two evaluations of the **same** model differ.
Measured on the two published checkpoints (`runs/p8_prereg_inputs.json`):

| checkpoint | metrics @ 45,000 | `final_val_loss` | difference |
|---|---|---|---|
| craft126m | 3.247622 | 3.294689 | **0.047068 nats** |
| base44m | 3.552360 | 3.515705 | **0.036651 nats** |

and the craft trajectory's residual sd around its own fitted line is
**0.024166 nats**.

**G7's registered threshold (0.02 nats) is below the instrument's own
repeatability (0.024–0.047 nats).** A `RESTART_BUMP` branch is therefore
consistent with a real warm-restart bump *and* with sampling noise, and this
run cannot separate the two. That is a **disclosure, not a change to the
registered rule** — the verdict computer prints it next to the gate, and the
rule, threshold and branch are untouched.

**The primary estimator is unaffected.** Gates G0–G6 use P4's harmonized
estimator (`train.cpt_bpe.english_val_loss`, 20 **fixed** windows, seed
12345), which is deterministic. Only the seam diagnostic uses the trainer's
noisy series.

---

## 3. WHAT HAPPENS NEXT

1. The session runs to step 61,035, or the 600-minute clean stop fires.
2. The registered read runs **only** if the target step was reached.
3. The artefacts come back as the public dataset `karthikeyanv2k/p8-craft-61k-s61035`
   (the checkpoint, both RNG states, `read.json`, `reversal_read.json`,
   `ckpt_summary.json`, the artefact manifest, the session state), or, if the
   in-kernel publish fails, from the kernel's own Output tab via
   `kernels output`. The slug carries the step because `kaggle datasets
   create` on an existing slug is a **silent no-op** — a step-stamped slug
   makes a collision impossible and the dataset self-describing.
4. `python runs\_p8_verdict.py` computes the nine gates, writes
   `runs/p8_verdict.json`, and `P8_RESULT.md` is written from it.
5. If G7 says `RESTART_BUMP` (it will), the constant-floor control arm
   **P8c** answers the attribution question. **It is already running** — see
   §4. It was registered (`P8C_PREREG.json`), built (`kaggle/push_p8c/`) and
   validated (164 launch checks + 14 trainer-diff checks + 45 prereg checks
   + 13 verdict-selftest checks, all passing) *before* it was launched, and
   it runs on family-acc1's quota with the owner's explicit consent given on
   2026-12-02.

---

## 4. P8c — THE CONSTANT-FLOOR CONTROL, RUNNING IN PARALLEL

| | |
|---|---|
| kernel | `p8c-constant-floor-control` on family-acc1 |
| version | **1**, RUNNING |
| launched | 2026-12-02, `python scripts\push_p8c.py main --i-have-permission` |
| quota | family-acc1 had **30.00 h, never spent**; 0.04 h used at first measurement |
| monitor | `python scripts\p8_monitor.py --arm p8c` |
| log | `python runs\_p8_log.py --arm p8c --times` |

**The kernel slug is not the metadata id.** The CLI derives a kernel's slug
from its TITLE, so the metadata id `p8c-const-floor` produced the kernel
`p8c-constant-floor-control`. Asking the API for the metadata id answers
**403**, which looks exactly like a rejected token. That is the same failure
shape that cost this project weeks of "the kernels API refuses us", so the
slug now lives in one table (`scripts/p8_arms.py`) and the family account's
real username is **measured from its token** rather than committed here.

### What the control's own log proves already

From the running session, before any verdict exists:

```
resumed at step 45000 (rng restored: True)
"sha256": "e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729"
"tokenizer_sha256": "26b1f9c67e08378096c166eab1628a34c693656fd6a51816faf5413b9edbb727"
+ python train/pretrain_const.py ... --lr 6e-5 --lr_schedule const_floor ...
[r0] step  46600/61035 loss 3.3718 lr 6.00e-05 tok/s 17,769
```

The resume checkpoint is byte-identical to P8's start, the tokenizer hash
matches, both RNG states restored, and **the learning rate is 6.00e-05 on
every single logged step**. That is gate C1's `constant_lr` condition being
satisfied in the live log, not asserted in a document.

### An intermediate observation — NOT the registered read

At the same step, on the same data stream, the two arms' own trainer evals:

| step | P8 (restarted cosine) | P8c (constant floor) | difference |
|---|---|---|---|
| 46,000 | 3.3027 | **3.2599** | P8c is **0.0428 nats lower** |

P8's +0.0551 seam excursion at step 46,000 is **absent** in P8c, whose
3.2599 sits +0.0123 above the pre-seam reference — under the 0.02 threshold.

**This is not P8c's result and it decides nothing.** It is the trainer's own
20-batch eval at an intermediate step, not the registered harmonized read at
step 61,035, and the registered comparison (C3) is computed from the two
endpoints by `runs/_p8c_verdict.py`. It is recorded here because it is a
measurement that exists, and because the alternative — mentioning it only if
the final verdict agrees with it — is how a record becomes a story.

### P8c's details

| | |
|---|---|
| question | did the extra 525,434,880 tokens make the model better, or did the learning-rate restart (2.493× the floor) make it better? |
| arm | the SAME 45,000-step checkpoint, the SAME corpus, the SAME tokens, the SAME batch, the SAME seed, the SAME optimiser and the SAME data stream — with the learning rate held **constant at 6.0e-05** |
| trainer | `train/pretrain_const.py`, **generated** from the pinned `train/pretrain.py` by `scripts/make_pretrain_const.py`; the gate proves the two return bit-identical learning rates for all 61,036 steps under the default schedule |
| registration | `P8C_PREREG.json` — gates C0–C4, the three C3 branches, the decision rule and the predictions, all written **before** any GPU time was spent on it |
| verdict | `runs/_p8c_verdict.py` — computed by code; its self-test proves it can report FAIL and INVALID |
| cost | ~8 GPU-h measured in flight, **$0** cash, on family-acc1's quota with consent |
| permission | writing to a family account needs the owner's explicit consent (`--i-have-permission`), because their quota and their name are theirs |

---

## 5. THE READ-PHASE FAILURE AND THE RECOVERY (2026-12-02, ~10:30)

**Both arms reached step 61,035. Both arms then failed the read phase, and
the publish cell never ran.**

| | |
|---|---|
| training outcome | `EVAL step 61035 val_loss 3.1904` (P8); `ranks rc=[0, 0] wall=567.0 min` — the training itself SUCCEEDED in both arms |
| failure | `ModuleNotFoundError: No module named 'ckpt_utils'` — in BOTH arms, at the same place |
| root cause | `scripts/p8_read.py` imports `train/cpt_bpe.py`, which imports `ckpt_utils` and `batchgen`. The builder's hand-written SOURCES list shipped 7 files and **not** those two. The launch gate (163 checks) verified every command's flags against the scripts' real `--help`, compiled every cell, and checked every `%%writefile` path — but never asked **whether every module a shipped script imports was itself shipped** |
| cost | ~9.5 GPU-h per arm produced valid checkpoints that sat in the kernels' Output folders; the registered read did not run; nothing was published |
| why both arms | the two arms are built from ONE set of cell strings, so a missing source is a missing source everywhere — the shared-instrument design propagated the bug to both arms instead of hiding it in one |

**What the gate now checks** (the check that did not exist): the launch gate
walks the import graph of every shipped file and fails if any non-stdlib
import does not resolve to another shipped file. It caught a SECOND latent
bug on its first run: the read instrument imports `PackedCorpus` from
`train/pretrain.py`, which the P8c arm did not ship (it ships the generated
`pretrain_const.py`). Both arms now validate 190+/190+.

**The recovery (all sha256-verified):**

1. Both checkpoints were downloaded from the kernels' Output tabs (Kaggle
   saves `/kaggle/working` even on an ERROR exit):
   `p8/craft/ckpt.pt` 1,510,374,853 B, sha256 `67346011b3e85f07…`, **step
   61035**, tokenizer sha matches; `p8c/craft/ckpt.pt` sha256
   `66dac4353dc7715b…`, **step 61035**, tokenizer sha matches.
2. Both were uploaded as public datasets `karthikeyanv2k/p8-61k-recovered`
   and `karthikeyanv2k/p8c-61k-recovered` (checkpoint + both RNG files +
   the ORIGINAL rank-0 training logs).
3. Two **read-recovery kernels** were built
   (`scripts/build_p8_read_kernel.py`) that import the registered
   READ/STATE/PUBLISH cells from the same builder, so the read commands
   cannot drift; they assert the recovered sha256, restore the original
   training log (so `rng restored: True` is parsed from the session that
   actually trained), run the registered read on BOTH checkpoints in one
   session, and publish under the REGISTERED step-stamped slugs. They
   train nothing. Validated 55/55 by `runs/_p8_read_validate.py`.
4. Pushed and launched: `karthikeyanv2k/p8-craft-read-recovery` (owner's
   4.42 h remaining) and `family-acc1/p8c-const-floor-read-recovery`
   (family-acc1, 22.47 h remaining, consent given).

**P8c's registered read is IN** (published at
`family-acc1/p8c-const-61k-s61035-family-acc1`, artefacts copied to
`runs/p8c/`):

| P8c registered read (20 fixed windows, seed 12345, both checkpoints in ONE session) | |
|---|---|
| harmonized old (the 45,000-step start) | **3.2786880** — reproduces P4's 3.2787; the instrument has not drifted (**C0 PASS**) |
| harmonized new (61,035, constant floor) | **3.2597502** |
| improvement | **+0.01894 nats** |
| C2 (registered threshold ≥ 0.050) | **FAIL — the constant-floor continuation improved the model by less than the registration predicted** |
| greedy copy8 | 0.746 → 0.627 (C4 will report this) |
| resume proof | `resumed at step 45000 (rng restored: True)` parsed from the ORIGINAL training log; resume sha `e6d9fd60…` = the registered start (**C1's provenance checks PASS**) |

**What C2's failure means, in one sentence:** at a constant 6.0e-05 floor
the extra 525,434,880 tokens bought only 0.019 nats (0.0012 nats per 1k
steps — 8× flatter than the pre-seam tail slope of −0.0100), so the model
was nearly converged under the finished schedule, and any larger gain P8
shows at its endpoint will have come from the RESTART, not the tokens.

The verdict computer refuses to run until P8's read arrives (it needs both
endpoints, by design). P8's recovery kernel is queued for a free GPU.

The kernel-slug trap fired twice more on the way: the CLI derives a
kernel's slug from its TITLE, so the metadata id `p8-read-recovery`
produced the kernel `p8-craft-read-recovery`, and `p8c-read-recovery`
produced `p8c-const-floor-read-recovery`. Both recovery slugs are now in
`scripts/p8_arms.py` with the rest of the measured facts.

**Preliminary, NOT the registered read** (the checkpoints' own
`final_val_loss`, a different random draw of the same estimator): P8
**3.2434**, P8c **3.2463** — 0.0029 apart, well inside the instrument's
own draw-to-draw spread (0.0367–0.0471 measured at the 45,000 seam). The
registered read decides; this line exists so the record is not surprised
by it later.

---

## 4. THE ARTEFACTS THAT MUST SURVIVE

The model's own bytes are worth ~$0; the **knowledge** is the asset. The
transport artefact is `df_lite_handover.zip` (+ its `.sha256` sidecar) and it
must be copied to **two** places: a cloud drive and an email attachment.
The exact hash is re-issued after every rebuild — read it from
`df_lite_handover.zip.sha256`, never from a message.
