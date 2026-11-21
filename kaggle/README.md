# Kaggle run: OBSERVE-1 Arm C

One notebook, no dataset upload, ~25 minutes on one T4.

## Steps

1. Go to **kaggle.com** → **Code** → **New Notebook**
2. **File → Import Notebook** → upload `df_lite/kaggle/observe1_xfer.ipynb`
3. Right sidebar → **Session options**:
   - **Accelerator**: `GPU T4 x2`
   - **Internet**: off (not needed)
4. **Run All**

That's it. The notebook writes its own source files, generates its own data, trains,
and prints the k sweep.

## What it runs

| Cell | Does | Time |
|---|---|---|
| 1 | generates 200k meta-training examples across 15 bases | ~2 min |
| 2 | packs to tensors | ~1 min |
| 3 | trains 3.2M params, 8000 steps | ~18 min |
| 4 | k sweep: k = 0, 1, 2, 3, 5, 8 | ~3 min |

## Reading the result

The model is trained on base 10 **capped at 1 carry**. Carry chaining is learned
across the other 14 bases. Test queries need **3 chained carries** in base 10.

- k = 0 → it must guess. Expect near 0.
- k rises → does chaining transfer from other bases via observation?

Reference points from Arm A (pure repetition, same model size):
`1 demo → 0.000 · 10 → 0.160 · 100 → 0.603 · 1000 → 0.950`

## If the session dies

Kaggle gives 12 h, we need ~25 min, so this is unlikely. But the notebook checkpoints
every 500 steps. To resume, rerun the training cell with `--resume` appended to the
command, then continue with the remaining cells.

## Getting results back

Outputs land in `/kaggle/working/dflite/runs/observe1_xfer_s1337/`:
`result.json`, `metrics.jsonl`, `ksweep.json`, `ckpt.pt`.

Save the notebook version (**Save Version**) — that preserves the output. Or download
`ksweep.json` from the Output tab.

## Quota

This costs ~25 min of the ~30 h/week GPU allowance on **one** account. Nothing here
requires the other accounts to wake up.
