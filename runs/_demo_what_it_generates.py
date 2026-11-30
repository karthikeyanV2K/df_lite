"""WHAT DOES THE MODEL ACTUALLY GENERATE RIGHT NOW?

    python runs/_demo_what_it_generates.py

WHY THIS FILE EXISTS
====================
The user asked what the model will generate. The honest answer needs the
TEXT, not a description of it - and the project's central empirical claim
is that the decoding settings, not the model, decide whether the output
loops. So this runs the same checkpoint three ways and prints the actual
completions side by side:

    GREEDY            the default - the failure everyone sees
    TEMP 1.0          plain sampling
    TEMP 1.0 + TOP-K 50   the RECOMMENDED decoder

It uses the project's OWN metric code (`scripts/metric_audit.py`'s
`copy_k`), so the numbers are the same numbers the paper reports, not a
re-implementation.

READ-ONLY: it loads a checkpoint and writes one small JSON next to this
script.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))

from model.gpt import GPT, GPTConfig                      # noqa: E402
from cpt_bpe import BpeCodec                              # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from metric_audit import copy_k                           # noqa: E402

DEFAULT_CKPT = ROOT / "kaggle" / "out_p4_s1_v7" / "dflite" / "runs" / \
    "lm126m_craft" / "ckpt.pt"
DEFAULT_TOK = ROOT / "kaggle" / "out_data" / "pretrain_data" / "tokenizer.json"

PROMPTS = [
    "The history of the Roman Empire begins",
    "In a small village by the sea,",
    "The scientist looked at the data and said,",
]


def sample(model, codec, prompt, max_new, mode, top_k=50, seed=None):
    ids = codec.encode_ids(prompt)
    device = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)
    block = model.cfg.block_size
    with torch.no_grad():
        for _ in range(max_new):
            if x.shape[1] > block:
                x = x[:, -block:]
            logits, _ = model(x)
            last = logits[:, -1, :].float()
            if mode == "greedy":
                nxt = last.argmax(dim=-1, keepdim=True)
            else:
                if mode == "topk":
                    k = min(top_k, last.shape[-1])
                    v, idx = torch.topk(last, k, dim=-1)
                    probs = torch.softmax(v, dim=-1)
                    pick = torch.multinomial(probs, num_samples=1,
                                             generator=gen)
                    # gather the VOCAB ID from the top-k index set - not
                    # the logit value (that would feed floats to the
                    # embedding and crash).
                    nxt = torch.gather(idx, -1, pick)
                else:
                    probs = torch.softmax(last, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1,
                                            generator=gen)
            x = torch.cat([x, nxt], dim=1)
    return codec.decode(x[0, len(ids):].tolist())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOK))
    ap.add_argument("--max_new", type=int, default=140)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--seed", type=int, default=777123)
    ap.add_argument("--out", default=str(ROOT / "runs" / "demo_generation.json"))
    ap.add_argument("--arms", default="greedy,sample,topk",
                    help="comma-separated: greedy,sample,topk")
    args = ap.parse_args()
    want = {a.strip() for a in args.arms.split(",") if a.strip()}

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    step = ck.get("step")
    tok_meta = ck.get("tokenizer") or {}
    del ck
    codec = BpeCodec(args.tokenizer)
    if tok_meta.get("sha256") and tok_meta["sha256"] != codec.sha256():
        raise SystemExit("tokenizer sha256 mismatch - refusing to generate")

    print("=" * 78)
    print("WHAT THE MODEL GENERATES RIGHT NOW")
    print("=" * 78)
    print(f"checkpoint : {args.ckpt}")
    print(f"model      : {cfg.n_layer}L {cfg.n_head}H {cfg.n_embd}d  "
          f"vocab {cfg.vocab_size}  step {step}")
    print(f"tokenizer  : sha256 {codec.sha256()[:16]}...  (matches the "
          f"checkpoint's own)")
    print()

    arms = [("GREEDY  (the default)", "greedy", 0),
            ("TEMP 1.0  (plain sampling)", "sample", 1),
            ("TEMP 1.0 + TOP-K 50  (RECOMMENDED)", "topk", 2)]
    arms = [a for a in arms if a[1] in want]
    rows = []
    t0 = time.time()
    for label, mode, seed_off in arms:
        print("-" * 78)
        print(label)
        print("-" * 78)
        for i, p in enumerate(PROMPTS[:args.prompts]):
            text = sample(model, codec, p, args.max_new, mode,
                          seed=args.seed + 1000 * seed_off + i)
            c8 = copy_k(text, 8)
            rows.append({"arm": label, "prompt": p, "text": text,
                         "copy8": c8})
            print(f"\n  PROMPT: {p}")
            print(f"  copy8 = {c8:.3f}")
            print("  " + "-" * 72)
            for ln in text.splitlines() or [""]:
                print("  | " + ln)
            if not text.strip():
                print("  | (empty)")
        print()

    print("=" * 78)
    print("THE SUMMARY - the project's own copy8 metric")
    print("=" * 78)
    print(f"{'arm':<40} {'copy8 (mean)':>14}")
    for label, _m, _s in arms:
        v = [r["copy8"] for r in rows if r["arm"] == label]
        if v:
            print(f"{label:<40} {sum(v)/len(v):>14.3f}")
    print()
    print("Read that table: the WEIGHTS are the same in all three arms.")
    print("Only the DECODER changed.")
    pathlib.Path(args.out).write_text(
        json.dumps({"ckpt": args.ckpt, "step": step, "max_new": args.max_new,
                    "seed": args.seed, "rows": rows},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}   ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
