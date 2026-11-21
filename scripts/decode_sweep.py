"""Which decoding strategy stops the 126M/44M from looping?

The failure under study: under greedy decoding, 10/20 craft and 12/20 base
completions loop one sentence more than half the time. This sweep runs the
same 20 registered prompts under a set of decoding strategies and measures
the repetition, so the fix is chosen from data instead of folklore.

Metrics (all text-level, computed on the generated text):
  loop_rate        fraction of completions where the most common sentence is
                   more than half of the sentences (the failure we care about)
  sent_share       mean share of the most common sentence
  copy4            fraction of generated 4-grams that repeat an earlier 4-gram
                   of the same completion (induction-driven copying, the
                   mechanism P5 found in the model)
  distinct_2/3     unique 2-/3-gram fractions (diversity)
  words            mean completion length

No quality metric is claimed: a model scores its own text well precisely when
the text is repetitive, so loss under the generator is not a judge here. The
samples are printed for eyeballing.

Usage:
    python scripts/decode_sweep.py --ckpt <ckpt.pt> --model craft126m \
        --max_new 150 --out data/curves/decode_sweep_craft.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))

# CPU etiquette: this sweep is a background job on the user's machine. It must
# never own every core by default. `--threads 0` keeps torch's own default.
THREADS = int(os.environ.get("DFLITE_THREADS", "2"))
if THREADS > 0:
    torch.set_num_threads(THREADS)
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
try:
    # Positive increments lower the process priority class on Windows, so the
    # job stays responsive for whatever the user is doing at the same time.
    os.nice(5)
except (AttributeError, OSError):
    pass

from cpt_bpe import BpeCodec  # noqa: E402
from fast_sample import (CachedSampler, PROMPTS, copy_rate, generate,  # noqa: E402
                          load_model, loop_info)

STRATEGIES = [
    {"name": "greedy", "strategy": "greedy"},
    {"name": "temp0.8_topk50", "strategy": "top_k", "temp": 0.8, "top_k": 50},
    {"name": "temp1.0", "strategy": "temp", "temp": 1.0},
    {"name": "top_p0.9_temp1.0", "strategy": "top_p", "temp": 1.0, "top_p": 0.9},
    {"name": "top_p0.92_temp0.8", "strategy": "top_p", "temp": 0.8, "top_p": 0.92},
    {"name": "min_p0.05_temp1.0", "strategy": "min_p", "temp": 1.0, "min_p": 0.05},
    {"name": "min_p0.1_temp0.8", "strategy": "min_p", "temp": 0.8, "min_p": 0.1},
    {"name": "typical_p0.9_temp1.0", "strategy": "typical_p", "temp": 1.0,
     "typical_p": 0.9},
    {"name": "rep_pen1.2_temp0.8_topk50", "strategy": "top_k", "temp": 0.8,
     "top_k": 50, "rep_penalty": 1.2},
    {"name": "no_repeat_4gram_temp0.8_topk50", "strategy": "top_k", "temp": 0.8,
     "top_k": 50, "no_repeat_ngram": 4},
    # The metric audit (scripts/metric_audit.py) showed the failure is
    # PHRASE-level, not sentence-level: every greedy completion repeats a word
    # 8-gram, and the longest repeated phrase averages 37 words. The
    # sentence-level breaker below therefore never fires (its output is
    # identical to plain greedy), while these phrase-level bans do work.
    {"name": "no_repeat_8gram_greedy", "strategy": "greedy",
     "no_repeat_ngram": 8},
    {"name": "no_repeat_8gram_temp0.8_topk50", "strategy": "top_k", "temp": 0.8,
     "top_k": 50, "no_repeat_ngram": 8},
    {"name": "greedy_loop_break", "strategy": "greedy", "loop_break": True},
]


def distinct_n(text: str, n: int) -> float:
    w = re.findall(r"[A-Za-z']+", text)
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer",
                    default=str(ROOT / "kaggle/out_data/pretrain_data/tokenizer.json"))
    ap.add_argument("--model", default="model")
    ap.add_argument("--max_new", type=int, default=150)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--seed", type=int, default=777123)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=THREADS,
                    help="CPU threads for this job (0 = torch default). "
                         "Kept small on purpose: this runs on the user's machine.")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these strategy names (resume support)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.threads and args.threads != torch.get_num_threads():
        torch.set_num_threads(args.threads)

    model, step = load_model(Path(args.ckpt), args.device)
    codec = BpeCodec(args.tokenizer)
    sampler = CachedSampler(model)
    prompts = PROMPTS[:args.prompts]

    # Resume: keep strategies already measured in the output file.
    results = []
    if args.out and Path(args.out).exists():
        try:
            prev = json.loads(Path(args.out).read_text(encoding="utf-8"))
            if prev.get("ckpt") == args.ckpt:
                results = prev.get("results", [])
                print(f"resuming: {len(results)} strategies already in {args.out}",
                      flush=True)
        except (json.JSONDecodeError, OSError):
            pass
    done = {r["summary"]["name"] for r in results}

    for spec in STRATEGIES:
        name = spec["name"]
        if name in done:
            continue
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        rows = []
        for i, p in enumerate(prompts):
            text = generate(model, codec, p, args.max_new,
                            strategy=spec.get("strategy", "greedy"),
                            temp=spec.get("temp", 1.0),
                            top_k=spec.get("top_k", 0),
                            top_p=spec.get("top_p", 0.0),
                            min_p=spec.get("min_p", 0.0),
                            typical_p=spec.get("typical_p", 0.0),
                            rep_penalty=spec.get("rep_penalty", 1.0),
                            no_repeat_ngram=spec.get("no_repeat_ngram", 0),
                            loop_break=spec.get("loop_break", False),
                            seed=args.seed + i, sampler=sampler)
            info = loop_info(text)
            rows.append({
                "prompt": p, "text": text,
                "looped": info["looped"],
                "max_sentence_share": info["max_sentence_share"],
                "copy4": copy_rate(text, 4),
                "distinct_2": distinct_n(text, 2),
                "distinct_3": distinct_n(text, 3),
                "words": len(re.findall(r"[A-Za-z']+", text)),
            })
        n = len(rows)
        agg = {
            "name": name,
            "spec": spec,
            "loop_rate": sum(r["looped"] for r in rows) / n,
            "sent_share": sum(r["max_sentence_share"] for r in rows) / n,
            "copy4": sum(r["copy4"] for r in rows) / n,
            "distinct_2": sum(r["distinct_2"] for r in rows) / n,
            "distinct_3": sum(r["distinct_3"] for r in rows) / n,
            "words": sum(r["words"] for r in rows) / n,
            "wall_s": time.time() - t0,
            "n": n,
        }
        results.append({"summary": agg, "rows": rows})
        print(f"{name:32s} loop {agg['loop_rate']:5.1%}  sent_share "
              f"{agg['sent_share']:.3f}  copy4 {agg['copy4']:.3f}  "
              f"d2 {agg['distinct_2']:.3f}  d3 {agg['distinct_3']:.3f}  "
              f"{agg['wall_s']:.0f}s", flush=True)

        # Write after EVERY strategy: a killed job must never lose finished work.
        out = {"ckpt": str(args.ckpt), "model": args.model, "step": step,
               "max_new": args.max_new, "seed": args.seed, "device": args.device,
               "threads": torch.get_num_threads(), "n_prompts": len(prompts),
               "results": results}
        if args.out:
            Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    if args.out:
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
