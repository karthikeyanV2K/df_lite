"""
Sample text from the trained 44M language model.

Loads a pretrain.py checkpoint (config + weights) and the BPE tokenizer, then
continues each prompt with the model. Used both for spot-checking quality and
as the entry point for the hybrid-core experiments that follow.

Usage:
  python eval/generate_lm.py --ckpt runs/lm44m_s1/ckpt.pt \
      --tokenizer tokenizer.json --temperature 0.8 \
      --prompts "The history of the Roman Empire" ...
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402

EOT = "<|eot|>"


@torch.no_grad()
def generate(model: GPT, ids: list[int], eot_id: int, max_new_tokens: int,
             temperature: float, top_k: int, device: str) -> list[int]:
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.cfg.block_size:])
        logits = logits[0, -1, :]
        if temperature <= 0:
            nxt = torch.argmax(logits).view(1, 1)
        else:
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[-1]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1).view(1, 1)
        idx = torch.cat([idx, nxt], dim=1)
        if int(nxt.item()) == eot_id:
            break
    return idx[0].tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--prompts", type=str, nargs="*", default=[])
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    from tokenizers import Tokenizer

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    step = int(ck.get("step", 0))

    tok = Tokenizer.from_file(args.tokenizer)
    eot_id = tok.token_to_id(EOT)
    if eot_id is None:
        eot_id = 0

    print(f"params={sum(p.numel() for p in model.parameters()):,} "
          f"step={step} temperature={args.temperature} top_k={args.top_k} "
          f"eot_id={eot_id} device={device}")
    print("=" * 70)

    prompts = args.prompts if args.prompts else [""]
    for p in prompts:
        ids = tok.encode(p).ids if p else [eot_id]
        t0 = time.time()
        out = generate(model, ids, eot_id, args.max_new_tokens, args.temperature, args.top_k, device)
        dt = time.time() - t0
        text = tok.decode(out, skip_special_tokens=True)
        print(f"\n>>> {p!r}")
        print(text)
        print(f"\n[{len(out) - len(ids)} tokens in {dt:.1f}s]")
        print("-" * 70)


if __name__ == "__main__":
    main()
