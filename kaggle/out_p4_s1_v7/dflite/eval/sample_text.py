"""Sample English text from a checkpoint (P4 prediction V5).

The craft run's whole point is to see real generated English, not only loss
numbers. This script produces, for a fixed list of 20 neutral prompts:

  - one GREEDY completion per prompt (deterministic), and
  - one temperature-1.0 completion per prompt (seeded, reproducible).

Both are capped at --max_new tokens and at the model's block size (the context
window slides left when a continuation would overflow it). Nothing is filtered,
truncated or re-ranked: the JSON is the raw decoded output.

Usage:
    python eval/sample_text.py \
        --ckpt runs/lm126m_craft/ckpt.pt \
        --tokenizer pretrain_data/tokenizer.json \
        --out runs/p4_eval/samples.json --max_new 200 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from cpt_bpe import BpeCodec  # noqa: E402

# Fixed before the run (P4_PREREG.json). Neutral, diverse, no task prompts.
PROMPTS = [
    "The history of the Roman Empire begins",
    "In a small village by the sea,",
    "The scientist looked at the data and said,",
    "Once upon a time, there was a",
    "The capital of France is",
    "Water boils at",
    "The quick brown fox",
    "Dear diary, today I",
    "The company reported quarterly earnings of",
    "To make a good cup of tea, first",
    "The mountain range stretched across",
    "In 1969, humans first",
    "The recipe calls for two cups of",
    "My grandmother always told me that",
    "The train arrived at the station",
    "Scientists have discovered that",
    "The lawyer opened the folder and",
    "On a cold winter morning,",
    "The football match ended",
    "The novel begins with a description of",
]


def sample_one(model: GPT, codec: BpeCodec, prompt: str, max_new: int,
               temperature: float, generator: torch.Generator | None) -> str:
    ids = codec.encode_ids(prompt)
    device = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=device)
    block = model.cfg.block_size
    for _ in range(max_new):
        if x.shape[1] > block:
            x = x[:, -block:]
        logits, _ = model(x)
        last = logits[:, -1, :].float()
        if temperature <= 0:
            nxt = last.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(last / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=generator)
        x = torch.cat([x, nxt], dim=1)
    return codec.decode(x[0, len(ids):].tolist())


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--seed", type=int, default=777123)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS),
                    help="use the first N registered prompts (smoke tests)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model = model.to(device)
    model.eval()
    step = ck.get("step")
    tok_meta = ck.get("tokenizer")
    del ck

    codec = BpeCodec(args.tokenizer)
    if tok_meta and tok_meta.get("sha256") != codec.sha256():
        raise SystemExit("tokenizer sha256 mismatch: the checkpoint was trained "
                         "with a different tokenizer")

    prompts = PROMPTS[: args.prompts]
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    greedy = [{"prompt": p,
               "text": sample_one(model, codec, p, args.max_new, 0.0, None)}
              for p in prompts]
    sampled = [{"prompt": p,
                "text": sample_one(model, codec, p, args.max_new, 1.0, gen)}
               for p in prompts]

    out = {
        "ckpt": args.ckpt, "step": step, "config": cfg.__dict__,
        "tokenizer": args.tokenizer,
        "tokenizer_sha256": codec.sha256(),
        "max_new": args.max_new, "seed": args.seed,
        "greedy": greedy, "temperature_1": sampled,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"wrote {args.out}: {len(greedy)} greedy + {len(sampled)} temp-1.0 "
          f"completions, {args.max_new} tokens each", flush=True)
    for row in sampled[:3]:
        print(f"  [{row['prompt'][:40]!r}] -> {row['text'][:140]!r}", flush=True)


if __name__ == "__main__":
    main()
