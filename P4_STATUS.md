# P4 craft run — CLOSED

Closed: 2026-11-20. Verdicts: **`P4_RESULT.md`** (regenerate with
`python scripts/p4_analyze.py data/p4_read --out P4_RESULT.md`).

## What P4 was

The first full-size run of the corrected pipeline: a **125,854,464-parameter**
from-scratch English model (16L/12H/768d, block 1024, 16k BPE, tied embeddings),
trained on the registered 2B-token packed corpus at
**45,000 steps x 32,768 tokens = 1,474,560,000 tokens**, on 2x T4 under DDP with
one clean stop and one resume. No pretrained weights, no rented GPU, $0.

## Verdicts (all four registered thresholds passed)

| id | measured | threshold | verdict |
|---|---|---|---|
| V1 val loss | craft **3.2787**, base 3.5340, delta **−0.2553** | craft ≤ 3.35, delta ≤ −0.15 | PASS |
| V2 DDP speedup | **1.944x**, 21,270 tok/s, 19.3 h projected | ≥ 1.6x, ≤ 22 h | PASS |
| V3 resume continuity | **+0.0170** nats, registered 100-step estimator | ≤ 0.05 | PASS |
| V4 stop fix | **0 / 3,200** newlines (Wilson [0, 0.12%]) | ≤ 1% | PASS |
| V5 samples | descriptive, 40 published verbatim | none registered | n/a |
| V6 reversal | descriptive, L8 exact 0.000 (base 0.000) | none registered | n/a |

V1 is the number the whole run exists for: **−0.2553 nats** below the 44M base,
measured with the same harmonized estimator, on the same device, in the same
session, on a checkpoint whose sha256 was asserted in-kernel against the
exported bytes. It clears the −0.15 bar by 0.105 nats and the 3.35 ceiling by
0.071 nats, at 2.88x the base's parameters and exactly the base's token budget.

V3 honesty note: the registered estimator is a 100-step mean (2 log lines at
`log_every 50`) and it passes at +0.0170. Longer windows do not all pass —
150 steps +0.1163, 250 steps +0.0502, 500 steps +0.0273, 2,000 steps −0.0318 —
because single-step loss noise at the boundary is ±0.11 nats, larger than the
0.05 threshold. The 2,000-step means falling *across* the boundary and the
continuous LR (3.08e-4 → 3.07e-4) are the evidence that the resume is sound;
the exact window choice is not something this estimator can settle. Stated in
`P4_RESULT.md` rather than buried.

## Session log

| kernel | version | outcome |
|---|---|---|
| p4-craft-s1 | v1 | ERROR (OOM): z-loss materialised full fp32 logits (537 MB x2/step) |
| p4-craft-s1 | v2 | ERROR (OOM): 16x1024 activations alone reached 14.24 GB of 15 GB |
| p4-craft-s1 | v3 | ERROR (torchrun): probe measured single T4 at 10,797 tok/s; torchrun's child resolved to the interpreter binary |
| p4-craft-s1 | v4 | ERROR by design: 2-process launcher works (1.82x) but **G2 FAIL** — 61,035 steps projected to 28.2 h > 22 h. Zero craft steps |
| p4-craft-s1 | v5 | ERROR (NCCL): rank-0-only initial val offset the collective sequences; the 1-element stop broadcast could not pair. Zero craft steps |
| p4-craft-s1 | v6 | ERROR (hardware): `cudaErrorECCUncorrectable` — bad T4, aborted at the probe |
| p4-craft-s1 | **v7** | **COMPLETE**: probe PASS, stop smoke PASS (both ranks rc 0 at step 57), clean stop at 24,168/45,000 |
| p4-craft-s2 | **v1** | **ERROR after the last step**: resumed with RNG restored, reached 45,000, wrote the checkpoint, then died in the read cell on `ModuleNotFoundError: No module named 'train'` |
| p4-craft-s3 | v1 | CANCELLED: pushed without its kernel source (Kaggle rejects an errored source), would have trained from scratch; killed by a no-op re-push |
| p4-craft-s3-read | v3 | ERROR: dataset checkpoint found and sha-verified, then `KeyError` in the probe-absence fallback |
| p4-craft-s3-read | **v4** | **COMPLETE**: no training, registered read only |

Total craft steps trained across the failing versions: **zero** — no checkpoint,
loss curve or sample from any of them exists.

## Measured facts

| quantity | value | source |
|---|---|---|
| params | 125,854,464 | `result.json` |
| single-GPU throughput | 10,942 tok/s | `data/p4_read/probe.json` |
| 2x T4 DDP throughput | 21,270 tok/s | same |
| DDP speedup | 1.944x | same |
| session 1 | 24,168 steps, 791.9 M tokens, 11.01 h, clean stop | `train_s1_rank0.log` |
| session 2 | 24,168 → 45,000 steps, 682.6 M tokens, 9.38 h | `train_s2_rank0.log` |
| final in-training val (z-loss, batch 8) | 3.2947 | `result.json` |
| registered harmonized val | **3.2787** | `p4_eval/val_loss.json` |
| cost | **20.94 GPU-h** ≈ 70% of the 30 h weekly pool | `data/p4_read/cost.json` |

## Artefacts

| what | where |
|---|---|
| craft checkpoint at step 45,000 | dataset `karthikeyanv2k/p4-craft-ckpts` (`craft_ckpt.pt`, sha256 `e6d9fd60…d6729`, 1,510,374,085 bytes) + both RNG files + `manifest.json` |
| registered read outputs | `data/p4_read/` (`val_loss.json`, `reversal_read.json`, `samples.json`, `read_meta.json`) |
| log-derived inputs | `data/p4_read/probe.json`, `train_s1_rank0.log`, `train_s2_rank0.log`, `SESSION_STATE.json`, `cost.json` |
| full session outputs | `kaggle/out_p4_s1_v7/`, `kaggle/out_p4_s2_v1/`, `kaggle/out_p4_s3_v4/` |
| verdicts | `P4_RESULT.md` |

## What P4 establishes
1. The corrected pipeline works end to end on free Kaggle: DDP, 12-hour session
   chaining, full RNG/optimizer/scaler resume, atomic checkpoints, in-kernel
   input-hash and checkpoint-sha verification.
2. A 126M from-scratch model at 1.47 B tokens is **0.255 nats better** than the
   44M base at the same token budget, and writes coherent multi-sentence
   English.
3. The stop-all-newlines read transfers to a 126M model unchanged (0/3,200).

## What P4 does not establish

- Nothing about quality relative to any external model: no benchmark suite, no
  held-out task, no comparison to any pretrained LM.
- Nothing about scaling: one size, one seed, one token budget. The 44M-vs-126M
  delta is a single point, not a curve.
- Nothing about the reversal tasks beyond "not trained on them": V6 = 0.000,
  as predicted, and it is descriptive only.
- The craft model has **no CPT** and has never been evaluated on any Phase 0/1/2
  task.

## Next decision (quota resets 2026-11-21T00:00Z)

Three candidate P5 directions, in the order I would rank them:

1. **White-box: does the induction circuit exist at 126M / 1.47 B tokens?**
   The stated goal is white-box interpretability and it is the only axis this
   project has not touched. Concretely: measure per-head "previous-token" and
   "induction" scores on repeated random sequences, locate the circuit, and
   register a prediction before looking. Cheap (2-4 GPU-h), uses the existing
   checkpoint, and produces either a clean positive or an informative negative.
2. **CPT dose-response at two base scales** (44M vs 126M) on the reversal task:
   does the stronger base need fewer CPT steps to reach the same exact-match?
   44M's d1/d0 rates are already registered (0.195-0.205 / 0.322-0.329), so the
   comparison is pre-existing. Costs ~3 arms x 1-2 h.
3. **A 350M run** — the measured ceiling (~5-6 weeks of quota at 21,270 tok/s).
   Not now: it buys a bigger model, not a better experiment, and the recipe
   would be scaled before anyone has looked inside the 126M.

**Chosen: direction 1.** The induction read ran on CPU at **0 GPU-hours**;
verdicts in `P5_RESULT.md`, record in `P5_STATUS.md`. Headline: the circuit
already exists at 43.7M / 1.47B tokens, so it is not what scale bought.

## Known hazards (kept for any future session)

- Only a COMPLETED kernel version can be a `kernel_source`; an errored version
  commits output but cannot be mounted — export to a dataset instead (A6).
- The Kaggle CLI silently skips subfolders on dataset upload; use a flat layout.
- The notebook process runs with `/kaggle/working` on `sys.path`, not the repo
  root: any in-process import of `train.*` / `model.*` needs an explicit
  `sys.path.insert`.
- A resume session does not rewrite `probe.json`, so the file only travels one
  hop; absence is recorded, not fatal (A6).
- `--max_minutes 650` + ~10 min setup stays under the 12 h cap; the weekly
  quota is the binding limit, and Kaggle bills wall-clock, not per GPU.
