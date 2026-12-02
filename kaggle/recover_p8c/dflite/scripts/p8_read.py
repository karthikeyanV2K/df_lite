"""P8 READ: the registered measurement of the 61,035-step continuation.

    python scripts/p8_read.py \
        --ckpt-old  <45,000-step craft ckpt> \
        --ckpt-new  <61,035-step craft ckpt> \
        --tokenizer <tokenizer.json> \
        --val_bin   <val.bin> \
        --out       runs/p8/read.json

WHAT IT MEASURES
----------------
1. The HARMONIZED val loss - P4's exact estimator
   (train/cpt_bpe.py::english_val_loss: 20 single 1024-token val.bin windows,
   seed 12345, CE only, no z-loss) - for BOTH checkpoints, in the same
   session, on the same device. P8's headline is the difference between the
   two, never a number copied from another session.

2. The SAME quantity on 200 fixed windows, per window, so the headline can
   carry a PAIRED bootstrap CI instead of a bare point estimate. The 20
   harmonized windows are the first 20 of the 200 (same seed), so the two
   measurements cannot disagree.

3. The GENERATION read under three decoders:
     greedy                    - the P6/P7 registered metric (copy8)
     temperature 1.0           - no truncation
     temperature 1.0 + top-k 50 - the decoder the project recommends
   for BOTH checkpoints, so "the model got better" cannot be an artefact of
   a decoder change.

SELF-CHECK
----------
The per-window implementation is asserted to reproduce the canonical
english_val_loss to 1e-6 on the same 20 windows. If that assertion fails,
the script raises instead of writing an artefact.

The metric implementations are IMPORTED from the canonical modules
(scripts/p6_eval.py, eval/fast_sample.py, train/cpt_bpe.py). Nothing here
re-implements copy8, the bootstrap or the sampler.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "scripts"))

THREADS = int(os.environ.get("DFLITE_THREADS", "2"))
if THREADS > 0:
    torch.set_num_threads(THREADS)
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

from cpt_bpe import BpeCodec, english_val_loss  # noqa: E402
from fast_sample import (CachedSampler, PROMPTS, generate, load_model,  # noqa: E402
                          loop_info)
from p6_eval import copy_k, max_rep_phrase, paired_bootstrap  # noqa: E402
from pretrain import PackedCorpus  # noqa: E402

HARMONIZED_WINDOWS = 20
HARMONIZED_SEED = 12345
WIDE_WINDOWS = 200
TOP_K = 50


def sha256_file(path: pathlib.Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@torch.no_grad()
def per_window_ce(model, corpus, device: str, n_windows: int,
                  seed: int) -> list[float]:
    """Per-window CE on fixed windows - mirrors english_val_loss exactly.

    english_val_loss draws `batches` windows of ONE sequence each from a
    numpy Generator seeded with `seed`. This does the same and returns the
    individual values instead of their mean, so a PAIRED comparison between
    two checkpoints is possible.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    out: list[float] = []
    for _ in range(n_windows):
        w = corpus.batch(1, rng).to(device)
        x, y = w[:, :-1], w[:, 1:]
        logits, _ = model(x, None)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                               y.reshape(-1), reduction="mean")
        out.append(float(loss.item()))
    model.eval()
    return out


@torch.no_grad()
def topk_arm(model, codec, prompts, max_new: int, seed: int) -> dict:
    """temperature 1.0 + top-k 50, with the project's canonical sampler."""
    sampler = CachedSampler(model)
    rows = []
    for i, p in enumerate(prompts):
        text = generate(model, codec, p, max_new, strategy="top_k", temp=1.0,
                        top_k=TOP_K, seed=seed + i, sampler=sampler)
        info = loop_info(text)
        rows.append({
            "prompt": p,
            "text": text,
            "looped": bool(info["looped"]),
            "max_sentence_share": float(info["max_sentence_share"]),
            "copy8": copy_k(text, 8),
            "max_rep_phrase": max_rep_phrase(text),
        })
    return {
        "summary": {
            "loop_rate": float(np.mean([r["looped"] for r in rows])),
            "copy8": float(np.mean([r["copy8"] for r in rows])),
            "max_rep_phrase": float(np.mean([r["max_rep_phrase"] for r in rows])),
            "n": len(rows),
        },
        "rows": rows,
    }


@torch.no_grad()
def temp_arm(model, codec, prompts, max_new: int, seed: int) -> dict:
    """temperature 1.0 with NO truncation - the third decoder control."""
    sampler = CachedSampler(model)
    rows = []
    for i, p in enumerate(prompts):
        text = generate(model, codec, p, max_new, strategy="temp", temp=1.0,
                        top_k=0, seed=seed + i, sampler=sampler)
        info = loop_info(text)
        rows.append({
            "prompt": p,
            "text": text,
            "looped": bool(info["looped"]),
            "max_sentence_share": float(info["max_sentence_share"]),
            "copy8": copy_k(text, 8),
            "max_rep_phrase": max_rep_phrase(text),
        })
    return {
        "summary": {
            "loop_rate": float(np.mean([r["looped"] for r in rows])),
            "copy8": float(np.mean([r["copy8"] for r in rows])),
            "max_rep_phrase": float(np.mean([r["max_rep_phrase"] for r in rows])),
            "n": len(rows),
        },
        "rows": rows,
    }


@torch.no_grad()
def greedy_arm(model, codec, prompts, max_new: int, seed: int) -> dict:
    """The P6/P7 registered generation read (GREEDY)."""
    from p6_eval import score_model  # local import: keeps the module's own path
    return score_model(model, codec, prompts, max_new, seed)


def read_model(path: pathlib.Path, device: str):
    model, step = load_model(path, device)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return model, int(ck.get("step", step or 0)), ck


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-old", required=True)
    ap.add_argument("--ckpt-new", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--val_bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--seed", type=int, default=777123)
    ap.add_argument("--wide_windows", type=int, default=WIDE_WINDOWS)
    args = ap.parse_args()

    device = args.device
    corpus = PackedCorpus(pathlib.Path(args.val_bin), 1024)
    codec = BpeCodec(args.tokenizer)
    prompts = PROMPTS[:args.prompts]

    old_path = pathlib.Path(args.ckpt_old)
    new_path = pathlib.Path(args.ckpt_new)

    out: dict = {
        "meta": {
            "estimator_harmonized": (
                "train.cpt_bpe.english_val_loss: 20 single 1024-token val.bin "
                "windows, seed 12345, CE only, no z-loss (P4's estimator)"),
            "estimator_wide": (
                "per-window CE on 200 fixed val.bin windows, seed 12345; the "
                "first 20 are the harmonized windows"),
            "generation": (f"greedy (P6/P7 registered) and temperature 1.0 + "
                           f"top-k {TOP_K}; {len(prompts)} prompts, "
                           f"max_new {args.max_new}, seed {args.seed}"),
            "device": device,
            "val_bin": str(args.val_bin),
            "val_tokens": int(corpus.n),
            "tokenizer": str(args.tokenizer),
            "tokenizer_sha256": sha256_file(pathlib.Path(args.tokenizer)),
            "old_ckpt": {"path": str(old_path), "sha256": sha256_file(old_path)},
            "new_ckpt": {"path": str(new_path), "sha256": sha256_file(new_path)},
        },
        "models": {},
    }

    for label, path in (("old", old_path), ("new", new_path)):
        print(f"== reading {label}: {path}", flush=True)
        model, step, ck = read_model(path, device)
        model.eval()
        tok_sha = (ck.get("tokenizer") or {}).get("sha256")
        harm = float(english_val_loss(model, corpus, device,
                                      HARMONIZED_WINDOWS, HARMONIZED_SEED))
        model.eval()
        per20 = per_window_ce(model, corpus, device, HARMONIZED_WINDOWS,
                              HARMONIZED_SEED)
        mean20 = float(np.mean(per20))
        drift = abs(mean20 - harm)
        assert drift < 1e-6, (
            f"per-window CE disagrees with the canonical estimator by "
            f"{drift:.3e} (> 1e-6); the read is broken, not the model")
        per_wide = per_window_ce(model, corpus, device, args.wide_windows,
                                 HARMONIZED_SEED)
        greedy = greedy_arm(model, codec, prompts, args.max_new, args.seed)
        temp1 = temp_arm(model, codec, prompts, args.max_new, args.seed)
        topk = topk_arm(model, codec, prompts, args.max_new, args.seed)
        out["models"][label] = {
            "step": step,
            "final_val_loss_trainer": ck.get("final_val_loss"),
            "tokenizer_sha256_in_ckpt": tok_sha,
            "harmonized_val_loss": harm,
            "harmonized_mean_from_per_window": mean20,
            "estimator_self_check_drift": drift,
            "wide_mean_val_loss": float(np.mean(per_wide)),
            "wide_per_window": per_wide,
            "greedy": greedy,
            "temp1": temp1,
            "topk50": topk,
        }
        print(f"   step {step}  harmonized {harm:.6f}  wide "
              f"{np.mean(per_wide):.6f}  greedy copy8 "
              f"{greedy['summary']['copy8']:.3f} loop "
              f"{greedy['summary']['loop_rate'] * 100:.1f}%  temp1 copy8 "
              f"{temp1['summary']['copy8']:.3f}  topk50 copy8 "
              f"{topk['summary']['copy8']:.3f}", flush=True)
        del model, ck
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    old = out["models"]["old"]
    new = out["models"]["new"]

    out["harmonized"] = {
        "old": old["harmonized_val_loss"],
        "new": new["harmonized_val_loss"],
        "improvement": old["harmonized_val_loss"] - new["harmonized_val_loss"],
    }
    wide_new = np.array(new["wide_per_window"], dtype=float)
    wide_old = np.array(old["wide_per_window"], dtype=float)
    out["wide"] = {
        "old_mean": float(wide_old.mean()),
        "new_mean": float(wide_new.mean()),
        "improvement": float(wide_old.mean() - wide_new.mean()),
        "delta_new_minus_old": paired_bootstrap(wide_new, wide_old),
    }
    for arm in ("greedy", "temp1", "topk50"):
        c_new = np.array([r["copy8"] for r in new[arm]["rows"]], dtype=float)
        c_old = np.array([r["copy8"] for r in old[arm]["rows"]], dtype=float)
        out[arm] = {
            "old": old[arm]["summary"],
            "new": new[arm]["summary"],
            "copy8_delta_new_minus_old": paired_bootstrap(c_new, c_old),
            "loop_delta": float(
                np.mean([r["looped"] for r in new[arm]["rows"]])
                - np.mean([r["looped"] for r in old[arm]["rows"]])),
        }

    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print("P8 READ SUMMARY")
    print(f"  harmonized old {out['harmonized']['old']:.6f} -> new "
          f"{out['harmonized']['new']:.6f}  improvement "
          f"{out['harmonized']['improvement']:+.6f} nats")
    d = out["wide"]["delta_new_minus_old"]
    print(f"  wide(200) delta(new-old) {d['delta']:+.6f} "
          f"[{d['ci_lo']:+.6f}, {d['ci_hi']:+.6f}]")
    for arm in ("greedy", "temp1", "topk50"):
        a = out[arm]
        print(f"  {arm:7s} copy8 old {a['old']['copy8']:.3f} -> new "
              f"{a['new']['copy8']:.3f}   loop old "
              f"{a['old']['loop_rate'] * 100:.1f}% -> new "
              f"{a['new']['loop_rate'] * 100:.1f}%")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
