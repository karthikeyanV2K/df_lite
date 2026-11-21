# 44M language model (S3 baseline) — done

**Trained: 45,000 steps, 1.48B tokens, final val_loss 3.5157.**

> **Audit (2026-11-14):** train 3.5803 vs val 3.5610 on the edu region, gap
> **-0.019** — the model did not memorize. BPB is **1.1150 train / 1.0683 val**;
> verbatim-reproduction probe finds no memorization. Full corrections, including
> the character-level-BPE fact and the OBSERVE-1 control that overturned the
> mechanism claim, are in `AUDIT.md`.
>
> **Naming:** the research plan's "Stage C" is the 3:1 Mamba-2 hybrid, gated on
> Stage B. This 44M Transformer is the **S3 baseline**, not Stage C. Stage B was
> never run. See `AUDIT.md` §5.

The first real language model of the project: 43,724,288 parameters, a 16k
**character-level** BPE tokenizer trained from scratch (no byte fallback — a known
defect to fix before code/multilingual work), random init, on FineWeb-Edu 90% +
FineWeb 10%.

| Check | Result |
|---|---|
| Params | 43,724,288 (11L / 512d / 8h / V=16384) |
| Initial val_loss | 9.82 (ln 16384 = 9.70) |
| @ 268M tokens (leg 1) | 4.02 |
| @ 1.48B tokens (final) | **3.52** |
| Throughput | ~45,000 tok/s on 2xT4 (DDP, corpus staged to /dev/shm) |
| Wall time | 100 min (leg 1) + ~8 h (leg 2), split across a quota boundary |

Lessons paid for during validation (each cheap because we validated first):
unquoted args in generated notebook code; `np.load` vs `np.memmap` on raw
uint16; OOM at batch 32; `/kaggle/input` FUSE random reads (fix: stage corpus
into `/dev/shm`, 2.2x throughput); step-count arithmetic (tokens/step is 32,768,
so 45,000 steps = 1.48B, not 22,500).

Kernels: `lm44m-pretrain-data` (corpus, CPU only), `lm44m-s1` (leg 1),
`lm44m-s2` (leg 2, resumed). Checkpoints: `df_lite/kaggle/out_s2/`.

H4 (the growth loop) ran: offline CPT on 3-operand addition at ≤1 carry, then
in-context demos on 3-carry. The **operation** was added — in-distribution
**0.958–0.998**, retention **0.998–1.000** — but the **composition** did not
transfer: k=6 was **0.000–0.010** on all three seeds, and correct, wrong, capped,
and zero demos were indistinguishable. The prior must contain the composition at
the operation's carry depth, not just the operation. Full result: `H4_RESULT.md`.
H5 ran that curriculum: CPT at ≤2 carries, test at 3 carries on fresh rows. The
composition moved from H4's floor to **0.498 / 0.800 / 0.634** at k=6, rising with the
demo count on every seed, with wrong-answer and capped-demo controls intact — the demos
need not show depth 3, so the model stretches a nearby prior composition rather than
copying it. But the registered growth gate (≥0.80) replicated on only **1 of 3** seeds,
so the pre-registered replication rule failed: one-step depth extrapolation is real but
seed-dependent at 3.2M params. Full result: `H5_RESULT.md`.
H6 ran the exact-depth positive control: CPT on the natural carry mix, test at exactly
3 carries. **All gates passed on 3/3 seeds** — k=6 **0.946 / 0.990 / 0.994**, format
validity 1.000, retention 0.998 — completing the depth-distance ladder: **0.977 /
0.644 / 0.003** at distance **0 / 1 / 2**, paired by seed and budget. H5's shortfall
was extrapolation strength, not task difficulty. The growth-loop boundary is now
quantitative: offline CPT must place the prior within one carry of the deployment
composition. Full result: `H6_RESULT.md`.
The arc is synthesized in `SYNTHESIS.md`: the growth loop works as offline prior
expansion plus deployment-time selection, demos bind format and never teach content,
and the cost of prior slack is now measured — 0.977 / 0.644 / 0.003 at one / one-carry
/ two-carry distances. Open for a future session: seed variance at distance 1, and the
ladder at 44M.

---
# STRUCTURE-1 Control

This is not the dream architecture. It is the **ruler** that tells us whether the dream is real.

## The question

Can a small model learn a **reusable addition rule** — digit + carry — and apply it to held-out digit positions and longer numbers?

If the control cannot do this with full repetition, no novel architecture will save it at this scale.

## What is here

```
df_lite/
  data/gen_structure1.py   # 3-digit addition splits
  model/gpt.py             # decoder-only Transformer: RMSNorm, RoPE, SwiGLU, tied embeddings
  train/train.py           # training + exact-match evaluation
  data/                    # generated datasets (not committed)
  runs/                    # checkpoints + metrics (not committed)
```

## Splits

| Split | Train | Test | What it isolates |
|---|---|---|---|
| `iid` | random 3-digit pairs | random 3-digit pairs | fit |
| `digit_position` | no 5 in the ones place | 5 in the ones place | digit rule |
| `carry` | at most one carry | three carries | carry rule |
| `length` | 3-digit operands | 4-digit operands | algorithm, not table |

Format: `123+456=0579` — answer zero-padded to `width+1` digits.

## Quick start

```powershell
cd X:\Ai\df_lite

# 1. Generate a small IID dataset
python data/gen_structure1.py --out_dir data/structure1_iid --split iid `
  --n_train 20000 --n_val 2000 --n_test 2000 --seed 1337

# 2. Smoke test on the RTX 3050 (4L/256d, ~3.4M params, ~1.5k steps)
python train/train.py --data data/structure1_iid --out runs/smoke_iid `
  --n_layer 4 --n_head 4 --n_embd 256 --block_size 32 `
  --batch_size 128 --steps 1500 --lr 1e-3 --eval_every 500 --eval_limit 100
```

## Full control run

```powershell
python data/gen_structure1.py --out_dir data/structure1_iid --split iid `
  --n_train 100000 --n_val 5000 --n_test 5000 --seed 1337

python train/train.py --data data/structure1_iid --out runs/control_iid `
  --n_layer 4 --n_head 4 --n_embd 256 --block_size 32 `
  --batch_size 256 --steps 6000 --lr 1e-3 --eval_every 1000 --eval_limit 200
```

Note: the canary that produced these results is **3,216,896 params** (4L / 256d /
4h, V=13). The 43.72M figure is the language model with V=16,384. The registered
plan asked for a 43.72M canary with three arms and a reverse arm; that experiment
was never run — see `AUDIT.md` §5.

## Gate

The control passes only if it exceeds a kNN/lookup baseline by **≥20 points** on the held-out split, and the result replicates across **3 seeds**.

Outcome on the 3.2M plain arm: **digit-position passes** (1.000 vs 1-NN 0.092, 3 seeds);
**carry composition and length binding fail** (0.000 vs 1-NN 0.014 / 0.002). The
registered 43.72M, three-arm version of this gate was never run — see `AUDIT.md` §5.

If it fails, fix the data/format/curriculum — not the architecture.

## Status

- [x] Data generator
- [x] Transformer model
- [x] Training/eval script
- [x] CUDA PyTorch installed
- [x] Local smoke test passed
- [x] IID control result
- [x] Held-out split results
- [x] Three-seed replication
- [x] OBSERVE-1 (sample-efficiency experiment) — **mechanism corrected in `AUDIT.md`**
- [ ] Registered program — S1/S2 baselines, BLiMP, Stage A (3 arms), Stage B, Stage C: **not run**; see `AUDIT.md` §5

## Rule

No scaling, no byte-level, no hybrid core, no code claims until the control passes.
The 44M LM is a separate S3 baseline; it does not satisfy this gate.
