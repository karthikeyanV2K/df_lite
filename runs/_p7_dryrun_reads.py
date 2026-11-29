"""Dry-run the P7 circuit read and the G5 copy-pressure read's IMPORTS and
its control measurement, on the real artefacts, WITHOUT writing anything.

This catches an import-order or signature error before the arms finish,
instead of after.

Read-only. One-shot.
"""
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "scripts"))
import p5_induction as p5  # noqa: E402

print("p5_induction imported OK")
print("  train module  :", p5.PackedCorpus.__module__)
print("  sys.path[0:4] :", sys.path[0:4])

from train.pretrain_ul import copy_mask  # noqa: E402
print("copy_mask imported OK:", copy_mask(np.arange(40, dtype=np.int64), 8).shape)

from scripts.p7_run import build_sets, CKPT, VAL_BIN  # noqa: E402
sets = build_sets()
print()
print("the head sets:")
for k in ("top1", "top3", "top8", "placebo1", "placebo3", "placebo8"):
    print(f"  {k:9s} {sets[k]}")

model, _ = p5.load_model(CKPT, random_init=False, seed=50505)
print()
print("model loaded:", sum(p.numel() for p in model.parameters()), "params")

# the control circuit read, ONE chunk only (16 of 128 sequences), just to
# prove the code path works end to end
vocab = model.cfg.vocab_size
seqs = p5.make_sequences("random", 16, 64, vocab, 50505, None)
t0 = time.time()
r = p5.run_family(model, seqs, 64, 16, ablate=None)
print(f"control read on 16 seqs: gain {r['gain']:+.3f} acc1 "
      f"{r['acc1_second']:.4f}  ({time.time()-t0:.1f}s)")
t0 = time.time()
r3 = p5.run_family(model, seqs, 64, 16, ablate=sets["top3"])
print(f"top-3 ablation on 16 seqs: gain {r3['gain']:+.3f} acc1 "
      f"{r3['acc1_second']:.4f}  ({time.time()-t0:.1f}s)")

# the G5 control measurement, ONE window
rng = np.random.default_rng(20261120)
corpus = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
hi = len(corpus) - 1024 - 1
starts = rng.integers(0, hi, size=6)
row = np.asarray(corpus[starts[0]:starts[0] + 1024]).astype(np.int64)
m = torch.from_numpy(copy_mask(row, 8))[1:]
x = torch.from_numpy(row[None, :])
t0 = time.time()
logits, _ = p5.forward_capture(model, x, 64, ablate=None, want_heads=False)
probs = torch.softmax(logits[0].float(), dim=-1)
tgt = x[0, 1:]
mm = m
p_tgt = probs[:-1].gather(1, tgt.unsqueeze(1)).squeeze(1)[mm]
print(f"G5 window 0: {int(mm.sum())} copy positions, "
      f"p(target) mean {float(p_tgt.mean()):.4f}  ({time.time()-t0:.1f}s)")
print()
print("ALL IMPORTS AND CODE PATHS OK")
