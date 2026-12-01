"""P6 read: does the training-side anti-repetition penalty break the loop?

Measures, for one or more checkpoints, the GENERATION-TIME repetition metrics
under the protocol P4 published (20 fixed prompts, greedy, 200 new tokens) so
the numbers are directly comparable with the craft baseline:

  loop_rate       fraction of completions whose most common sentence is more
                  than half of the sentences (the failure)
  sent_share      mean share of the most common sentence (CONTINUOUS - the
                  primary metric, because with 20 prompts a binary rate has
                  almost no power)
  copy4           fraction of generated 4-grams that repeat an earlier 4-gram
                  of the same completion (the induction circuit firing on the
                  model's own output)
  distinct_2/3    unique 2-/3-gram fractions (diversity)
  words           completion length

The first checkpoint given is the CONTROL; every other checkpoint is compared
against it with a paired bootstrap over prompts and an exact McNemar test on
the binary loop flag.

Usage:
    python scripts/p6_eval.py \
        --ckpts A0=kaggle/.../a0/ckpt.pt A1=kaggle/.../a1/ckpt.pt \
        --max_new 200 --out runs/p6/generation.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))

THREADS = int(os.environ.get("DFLITE_THREADS", "2"))
if THREADS > 0:
    torch.set_num_threads(THREADS)
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
try:
    os.nice(5)
except (AttributeError, OSError):
    pass

from cpt_bpe import BpeCodec  # noqa: E402
from fast_sample import (CachedSampler, PROMPTS, copy_rate, generate,  # noqa: E402
                          load_model, loop_info)

# The metric audit (scripts/metric_audit.py) showed that the sentence-level
# metric UNDER-detects this failure: the model repeats a multi-sentence UNIT
# ("The Roman Empire was founded by Constantine I in A.D. 330, after which
# Constantine I was deposed ..."), and the sentence splitter breaks that unit
# at "A.D.", so the most common sentence is only 30% of the text while the
# completion is plainly looping. The word-level metrics below do not have that
# failure mode, and copy8 is P6's registered primary metric.
WORD = re.compile(r"[A-Za-z']+")


def words_of(text: str) -> list[str]:
    return WORD.findall(text)


def copy_k(text: str, k: int) -> float:
    """Share of generated word k-grams that repeat an earlier k-gram."""
    w = words_of(text)
    grams = [tuple(w[i:i + k]) for i in range(len(w) - k + 1)]
    if not grams:
        return 0.0
    seen = set()
    reps = 0
    for g in grams:
        if g in seen:
            reps += 1
        else:
            seen.add(g)
    return reps / len(grams)


def max_rep_phrase(text: str) -> int:
    """Longest word n-gram that occurs at least twice in the completion."""
    w = words_of(text)
    for k in range(min(len(w), 40), 0, -1):
        grams = [tuple(w[i:i + k]) for i in range(len(w) - k + 1)]
        if len(grams) != len(set(grams)):
            return k
    return 0


def phrase_loop_k(text: str, k: int) -> bool:
    w = words_of(text)
    grams = [tuple(w[i:i + k]) for i in range(len(w) - k + 1)]
    return len(grams) != len(set(grams))

BOOTSTRAP_SEED = 987654
N_BOOTSTRAP = 10000


def distinct_n(text: str, n: int) -> float:
    w = re.findall(r"[A-Za-z']+", text)
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = N_BOOTSTRAP,
                     seed: int = BOOTSTRAP_SEED) -> dict:
    """CI for mean(a) - mean(b), resampling the PAIRED units (prompts)."""
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, d.size, size=(n, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "n_units": int(d.size), "n_resamples": n, "seed": seed}


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact two-sided McNemar on paired binary outcomes (a=control, b=arm)."""
    a = a.astype(bool)
    b = b.astype(bool)
    n01 = int((a & ~b).sum())      # control loops, arm does not
    n10 = int((~a & b).sum())      # control does not, arm loops
    n = n01 + n10
    if n == 0:
        return {"n_discordant": 0, "p_value": 1.0, "control_only": 0, "arm_only": 0}
    k = min(n01, n10)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n)
    return {"n_discordant": n, "p_value": float(p),
            "control_only": n01, "arm_only": n10}


def score_model(model, codec, prompts, max_new: int, seed: int) -> dict:
    sampler = CachedSampler(model)
    rows = []
    for i, p in enumerate(prompts):
        text = generate(model, codec, p, max_new, strategy="greedy",
                        seed=seed + i, sampler=sampler)
        info = loop_info(text)
        rows.append({
            "prompt": p, "text": text,
            "looped": bool(info["looped"]),
            "max_sentence_share": float(info["max_sentence_share"]),
            "n_sentences": int(info["n_sentences"]),
            "copy4": copy_rate(text, 4),
            "copy8": copy_k(text, 8),
            "copy12": copy_k(text, 12),
            "max_rep_phrase": max_rep_phrase(text),
            "phrase_loop8": bool(phrase_loop_k(text, 8)),
            "distinct_2": distinct_n(text, 2),
            "distinct_3": distinct_n(text, 3),
            "words": len(re.findall(r"[A-Za-z']+", text)),
        })
    n = len(rows)
    agg = {
        "loop_rate": float(np.mean([r["looped"] for r in rows])),
        "loops": int(sum(r["looped"] for r in rows)),
        "sent_share": float(np.mean([r["max_sentence_share"] for r in rows])),
        "copy4": float(np.mean([r["copy4"] for r in rows])),
        "copy8": float(np.mean([r["copy8"] for r in rows])),
        "copy12": float(np.mean([r["copy12"] for r in rows])),
        "max_rep_phrase": float(np.mean([r["max_rep_phrase"] for r in rows])),
        "phrase_loop8_rate": float(np.mean([r["phrase_loop8"] for r in rows])),
        "distinct_2": float(np.mean([r["distinct_2"] for r in rows])),
        "distinct_3": float(np.mean([r["distinct_3"] for r in rows])),
        "words": float(np.mean([r["words"] for r in rows])),
        "n": n,
    }
    return {"summary": agg, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--control", default=None,
                    help="name of the control checkpoint (default: the first "
                         "--ckpts entry). The craft baseline is a REFERENCE, "
                         "not the control: the control for P6 is arm A0.")
    ap.add_argument("--tokenizer",
                    default=str(ROOT / "kaggle/out_data/pretrain_data/tokenizer.json"))
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--seed", type=int, default=777123)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=THREADS)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    codec = BpeCodec(args.tokenizer)
    prompts = PROMPTS[:args.prompts]
    models: dict = {}

    for spec in args.ckpts:
        name, _, path = spec.partition("=")
        model, step = load_model(Path(path), args.device)
        print(f"== {name} (step {step}) ==", flush=True)
        res = score_model(model, codec, prompts, args.max_new, args.seed)
        res["ckpt"] = path
        res["step"] = step
        models[name] = res
        a = res["summary"]
        print(f"  loop {a['loop_rate']:5.1%} ({a['loops']}/{a['n']})  "
              f"copy8 {a['copy8']:.3f}  max_rep_phrase {a['max_rep_phrase']:.1f}w  "
              f"sent_share {a['sent_share']:.3f}  copy4 {a['copy4']:.3f}  "
              f"d2 {a['distinct_2']:.3f}  d3 {a['distinct_3']:.3f}  "
              f"words {a['words']:.0f}", flush=True)
        del model

    # paired comparisons against the control
    control = args.control or args.ckpts[0].partition("=")[0]
    comps: dict = {}
    if len(models) > 1:
        c = models[control]
        for name, m in models.items():
            if name == control:
                continue
            ss_a = np.array([r["max_sentence_share"] for r in c["rows"]])
            ss_b = np.array([r["max_sentence_share"] for r in m["rows"]])
            cp_a = np.array([r["copy4"] for r in c["rows"]])
            cp_b = np.array([r["copy4"] for r in m["rows"]])
            c8_a = np.array([r["copy8"] for r in c["rows"]])
            c8_b = np.array([r["copy8"] for r in m["rows"]])
            mr_a = np.array([r["max_rep_phrase"] for r in c["rows"]])
            mr_b = np.array([r["max_rep_phrase"] for r in m["rows"]])
            lp_a = np.array([r["looped"] for r in c["rows"]])
            lp_b = np.array([r["looped"] for r in m["rows"]])
            comps[name] = {
                "copy8_delta": paired_bootstrap(c8_b, c8_a),
                "max_rep_phrase_delta": paired_bootstrap(mr_b, mr_a),
                "sent_share_delta": paired_bootstrap(ss_b, ss_a),
                "copy4_delta": paired_bootstrap(cp_b, cp_a),
                "loop_mcnemar": mcnemar_exact(lp_a, lp_b),
                "loop_rate_delta": float(lp_b.mean() - lp_a.mean()),
            }
            d = comps[name]
            print(f"-- {name} vs {control}: copy8 (PRIMARY) "
                  f"{d['copy8_delta']['delta']:+.3f} "
                  f"[{d['copy8_delta']['ci_lo']:+.3f}, "
                  f"{d['copy8_delta']['ci_hi']:+.3f}]  max_rep_phrase "
                  f"{d['max_rep_phrase_delta']['delta']:+.2f} "
                  f"[{d['max_rep_phrase_delta']['ci_lo']:+.2f}, "
                  f"{d['max_rep_phrase_delta']['ci_hi']:+.2f}]  sent_share "
                  f"{d['sent_share_delta']['delta']:+.3f}  copy4 "
                  f"{d['copy4_delta']['delta']:+.3f}  loop "
                  f"{d['loop_rate_delta']:+.1%} McNemar p="
                  f"{d['loop_mcnemar']['p_value']:.4f}", flush=True)

    out = {"meta": {"max_new": args.max_new, "n_prompts": len(prompts),
                    "seed": args.seed, "strategy": "greedy",
                    "device": args.device, "threads": torch.get_num_threads(),
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "n_bootstrap": N_BOOTSTRAP,
                    "control": control},
           "models": models, "comparisons": comps}
    if args.out:
        p = ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
