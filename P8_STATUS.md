# P8 STATUS — the 126M craft model's continuation to the end of the corpus

**One line:** P8 resumes the 126M craft checkpoint at step 45,000 and trains
it to step **61,035** = 1,999,994,880 tokens = **99.9997%** of the 2B-token
corpus, then measures whether it got better. **The run is IN FLIGHT on
Kaggle's free GPU**, launched from this machine.

| | |
|---|---|
| kernel | `karthikeyanv2k/p8-craft-continuation` |
| version | **3** (version 2 failed in 9 s — see the launch record below) |
| account | **karthikeyanv2k** (the project owner's own account) |
| machine | NvidiaTeslaT4 ×2, `enableGpu=True`, `enableInternet=True` |
| attached inputs | `karthikeyanv2k/p6-lm44m-pretrain-data`, `karthikeyanv2k/p4-craft-ckpts`, `karthikeyanv2k/p3-common` — **all public** |
| quota before | 13.89 h left of 30; refresh 2026-12-05T00:00:00Z |
| monitor | `python scripts\p8_monitor.py` |
| log tail | `python runs\_p8_log.py --times` |
| verdict | `python runs\_p8_verdict.py` (after the artefacts arrive) |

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

### Throughput: this instance is ~2–3× slower than P4's, and it is getting faster

| | P4's craft run (Nov) | P8's session (Dec) |
|---|---|---|
| hardware | 2× T4 | 2× T4 |
| trainer file | sha256 `43bafa4f…` | **the same file, byte-identical** |
| command | identical except `--steps 45000` / `61035` | same |
| median throughput | **20,328 tok/s** | **6,478 → 12,114 tok/s and rising** |

The first measurements were alarming: 6,478 tok/s against a registered cost
estimate of 6.85 GPU-hours, which would have needed 20.8 GPU-hours. The rate
then climbed steadily:

| step | 45,050 | 45,500 | 46,000 | 46,250 |
|---|---|---|---|---|
| tok/s | 6,478 | 8,866 | 11,110 | **12,114** |

**What was ruled out, and how.** The trainer file is byte-identical to the
one P4 ran (sha256 `43bafa4f5521f44a134881064e5ec267f201ffbd5bab9cc791d44188648945e9`,
compared against P4's own output copy), the command line is identical apart
from `--steps` and `--max_minutes`, and the DDP launcher is identical (two
processes, explicit `RANK`/`WORLD_SIZE`, `CUDA_VISIBLE_DEVICES` per rank,
`OMP_NUM_THREADS=1`). So the code is not the cause. The corpus mount, the
tokenizer and the checkpoint are the same bytes. **What remains is the
instance**: Kaggle's free tier hands out different machines, and this one
started slow and is accelerating.

**Consequence for the plan.** If the rate keeps climbing toward P4's
20,328 tok/s the run reaches step 61,035 inside the notebook's 600-minute
clean stop. If it plateaus, the clean stop fires first and the run is
**continued in the next session** — which is why the notebook was changed to
resume from a published continuation checkpoint and to **skip the registered
read unless the session actually reached the target step**. A read of an
intermediate checkpoint would be a number that is not P8's result, published
under P8's name. That is now impossible by construction, and the launch gate
checks it (158 checks, 0 failed).

### The trajectory so far

| step | train loss | note |
|---|---|---|
| 45,050 | 3.3713 | first post-seam log line |
| 46,000 | **EVAL val_loss 3.3027** | the first post-seam evaluation |
| 46,250 | 3.3028 | |

The pre-seam reference (the trainer's own eval series at step 45,000) is
**3.247622**. The first post-seam evaluation is **+0.055 nats above it**, and
the registered seam-bump threshold is 0.02 nats. **Gate G7 will therefore
report `RESTART_BUMP`**, and the preregistration's consequence applies:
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
3. The artefacts come back as the public dataset `karthikeyanv2k/p8-craft-61k`
   (the checkpoint, both RNG states, `read.json`, `reversal_read.json`,
   `ckpt_summary.json`, the artefact manifest, the session state), or, if the
   in-kernel publish fails, from the kernel's own Output tab via
   `kernels output`.
4. `python runs\_p8_verdict.py` computes the nine gates, writes
   `runs/p8_verdict.json`, and `P8_RESULT.md` is written from it.
5. If G7 says `RESTART_BUMP`, the constant-floor control arm is registered
   and run — on a family account's 30 h of unused quota, with the owner's
   explicit consent.

---

## 4. THE ARTEFACTS THAT MUST SURVIVE

The model's own bytes are worth ~$0; the **knowledge** is the asset. The
transport artefact is `df_lite_handover.zip` (+ its `.sha256` sidecar) and it
must be copied to **two** places: a cloud drive and an email attachment.
The exact hash is re-issued after every rebuild — read it from
`df_lite_handover.zip.sha256`, never from a message.
