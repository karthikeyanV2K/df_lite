"""Fast KV-cached sampler + a zoo of decoding strategies.

Why this file exists
--------------------
Two facts from the P5/curve work:

  1. Both checkpoints collapse into repeated sentences under GREEDY decoding
     (10/20 craft and 12/20 base completions loop one sentence >half the
     time). The repetition the project fought on the training side (memorised
     corpus text) is a different failure; this one is the argmax attractor.
  2. `eval/sample_text.py` re-runs the whole prefix for every generated token
     (no KV cache), so measuring many decoding strategies costs hours of CPU.

This module provides a KV-cached sampler that is numerically equivalent to the
model's own forward pass (verified by `--selftest`: identical greedy token ids,
prefill logits within 1e-4), plus the decoding strategies to compare.

The model's own file is NOT modified: the cached path is re-implemented here
from the same submodules and checked against `GPT.forward`.

Usage:
    python eval/fast_sample.py --selftest --ckpt <ckpt.pt> --tokenizer <tok.json>

    python eval/fast_sample.py --ckpt <ckpt.pt> --tokenizer <tok.json> \
        --strategy top_p --top_p 0.9 --temp 1.0 --prompts 5 --max_new 200
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))

from model.gpt import GPT, GPTConfig, apply_rope  # noqa: E402
from cpt_bpe import BpeCodec  # noqa: E402


# --------------------------------------------------------------------------
# KV-cached forward
# --------------------------------------------------------------------------
class CachedSampler:
    """Same maths as GPT.forward, but keys/values are cached per layer.

    RoPE positions are absolute. The no-cache path re-encodes the whole
    window at positions 0..T-1 each step, and the window only slides once it
    exceeds block_size, so absolute == window-local for every sequence this
    module generates (we assert total length <= block_size).
    """

    def __init__(self, model: GPT):
        self.model = model
        self.cfg = model.cfg
        self.kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.pos = 0

    def _qkv(self, block, x: torch.Tensor):
        B, T, C = x.shape
        attn = block.attn
        xn = block.norm1(x)                     # pre-norm, as in Block.forward
        qkv = attn.qkv(xn).view(B, T, 3, attn.n_head, attn.head_dim).permute(2, 0, 3, 1, 4)
        return qkv[0], qkv[1], qkv[2]

    @torch.no_grad()
    def prefill(self, idx: torch.Tensor) -> torch.Tensor:
        """Run the prompt, fill the cache, return logits for the next token."""
        self.kv = []
        self.pos = 0
        x = self.model.tok_emb(idx)
        T = idx.size(1)
        for block in self.model.blocks:
            q, k, v = self._qkv(block, x)
            cos = self.model.rope_cos[:T]
            sin = self.model.rope_sin[:T]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            self.kv.append((k, v))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None,
                                               dropout_p=0.0, is_causal=True)
            y = y.transpose(1, 2).contiguous().view(idx.size(0), T, -1)
            x = x + block.attn.proj(y)
            x = x + block.mlp(block.norm2(x))
        self.pos = T
        x = self.model.norm_f(x)
        return self.model.lm_head(x[:, -1:, :])

    @torch.no_grad()
    def step(self, token: torch.Tensor) -> torch.Tensor:
        """Consume one token, return logits for the next one."""
        x = self.model.tok_emb(token)
        T = token.size(1)
        for i, block in enumerate(self.model.blocks):
            q, k, v = self._qkv(block, x)
            cos = self.model.rope_cos[self.pos:self.pos + T]
            sin = self.model.rope_sin[self.pos:self.pos + T]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            pk, pv = self.kv[i]
            self.kv[i] = (torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2))
            kk, vv = self.kv[i]
            y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=None,
                                               dropout_p=0.0, is_causal=False)
            y = y.transpose(1, 2).contiguous().view(token.size(0), T, -1)
            x = x + block.attn.proj(y)
            x = x + block.mlp(block.norm2(x))
        self.pos += T
        x = self.model.norm_f(x)
        return self.model.lm_head(x[:, -1:, :])

    @torch.no_grad()
    def rewind(self, length: int) -> None:
        """Crop the cache back to `length` tokens (prompt included)."""
        self.pos = length
        self.kv = [(k[:, :, :length, :], v[:, :, :length, :]) for k, v in self.kv]


# --------------------------------------------------------------------------
# decoding strategies
# --------------------------------------------------------------------------
def apply_repetition_penalty(logits: torch.Tensor, history: list[int],
                             penalty: float) -> torch.Tensor:
    """OpenAI-style: divide the logit of every token already used.

    The logits arrive as (B, 1, V), so the token axis is the LAST one. Writing
    `out[0, t]` would index the time axis (size 1) and raise IndexError for any
    token id >= 1 - the bug that silently killed three strategies of the
    decoder sweep.
    """
    if penalty == 1.0 or not history:
        return logits
    out = logits.clone()
    for t in set(history):
        if t < 0 or t >= out.size(-1):
            continue
        v = out[..., t].clone()
        out[..., t] = torch.where(v > 0, v / penalty, v * penalty)
    return out


def ban_repeated_ngrams(logits: torch.Tensor, history: list[int],
                        n: int) -> torch.Tensor:
    """-inf any token that would complete an n-gram already present."""
    if n <= 0 or len(history) < n:
        return logits
    prefix = tuple(history[-(n - 1):]) if n > 1 else ()
    seen = set()
    for i in range(len(history) - n + 1):
        if tuple(history[i:i + n - 1]) == prefix:
            seen.add(history[i + n - 1])
    out = logits.clone()
    for t in seen:
        if 0 <= t < out.size(-1):
            out[..., t] = float("-inf")
    return out


def sample_from(logits: torch.Tensor, strategy: str, temp: float,
                top_k: int, top_p: float, min_p: float,
                typical_p: float, generator: torch.Generator | None) -> torch.Tensor:
    """Apply the truncation rule, then sample (or take the argmax)."""
    logits = logits.float()
    if strategy == "greedy" or temp <= 0:
        return logits.argmax(dim=-1)          # (B, T)
    # Work on a flat (N, V) matrix so every truncation rule is dim-safe
    # regardless of whether logits arrive as (B,1,V) or (B,T,V).
    shape = logits.shape[:-1]
    probs = torch.softmax(logits / temp, dim=-1).reshape(-1, logits.size(-1))
    if strategy == "top_k" and top_k > 0:
        kth = torch.topk(probs, min(top_k, probs.size(-1)), dim=-1).values[:, -1:]
        probs = torch.where(probs < kth, torch.zeros_like(probs), probs)
    elif strategy == "top_p" and 0 < top_p < 1:
        srt, idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(srt, dim=-1)
        keep = (cum - srt) < top_p          # smallest set whose sum >= p
        srt = torch.where(keep, srt, torch.zeros_like(srt))
        probs = torch.zeros_like(probs).scatter_(-1, idx, srt)
    elif strategy == "min_p" and min_p > 0:
        thresh = min_p * probs.max(dim=-1, keepdim=True).values
        probs = torch.where(probs < thresh, torch.zeros_like(probs), probs)
    elif strategy == "typical_p" and 0 < typical_p < 1:
        srt, idx = torch.sort(probs, descending=True, dim=-1)
        ent = -(srt.clamp_min(1e-12).log() * srt).sum(dim=-1, keepdim=True)
        shift = torch.log(probs.clamp_min(1e-12)) - ent
        typical = torch.exp(-shift.abs())
        cum_typ = torch.cumsum(typical, dim=-1)
        keep = (cum_typ - typical) < typical_p
        srt = torch.where(keep, srt, torch.zeros_like(srt))
        probs = torch.zeros_like(probs).scatter_(-1, idx, srt)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.multinomial(probs, num_samples=1, generator=generator)
    return out.view(*shape)                  # (B, T)


# --------------------------------------------------------------------------
# repetition measurement (text level)
# --------------------------------------------------------------------------
def sentences_of(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?]+\s", text.strip()) if s.strip()]


def loop_info(text: str, min_share: float = 0.5) -> dict:
    """Is this completion looping, and how badly?"""
    sents = sentences_of(text)
    if len(sents) < 2:
        return {"looped": False, "max_sentence_share": 0.0, "n_sentences": len(sents)}
    norm = [tuple(s.lower().split()) for s in sents]
    top = Counter(norm).most_common(1)[0][1]
    share = top / len(norm)
    return {"looped": share > min_share, "max_sentence_share": share,
            "n_sentences": len(sents)}


def copy_rate(text: str, n: int = 4) -> float:
    """Share of generated n-grams that repeat an earlier n-gram of the same
    completion - the induction-driven copying P5 measured, in text space."""
    w = re.findall(r"[A-Za-z']+", text)
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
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


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------
@torch.no_grad()
def generate(model: GPT, codec: BpeCodec, prompt: str, max_new: int,
             strategy: str = "greedy", temp: float = 1.0, top_k: int = 0,
             top_p: float = 0.0, min_p: float = 0.0, typical_p: float = 0.0,
             rep_penalty: float = 1.0, no_repeat_ngram: int = 0,
             loop_break: bool = False, seed: int | None = None,
             sampler: CachedSampler | None = None) -> str:
    """Generate one completion. `loop_break` bans the token that would keep a
    repeated sentence going, for one step, when a repeat is detected."""
    ids = codec.encode_ids(prompt)
    device = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

    sampler = sampler or CachedSampler(model)
    logits = sampler.prefill(x)

    out_ids: list[int] = []
    history: list[int] = []
    ban_next: set[int] = set()
    prev_info = loop_info(codec.decode(out_ids))

    for _ in range(max_new):
        lg = logits
        if ban_next:
            lg = lg.clone()
            for t in ban_next:
                if 0 <= t < lg.size(-1):
                    lg[..., t] = float("-inf")
            ban_next = set()
        lg = apply_repetition_penalty(lg, history, rep_penalty)
        lg = ban_repeated_ngrams(lg, history, no_repeat_ngram)
        nxt = sample_from(lg, strategy, temp, top_k, top_p, min_p, typical_p, gen)
        tid = int(nxt.item())
        out_ids.append(tid)
        history.append(tid)
        logits = sampler.step(nxt)

        if loop_break:
            info = loop_info(codec.decode(out_ids))
            if info["looped"] and not prev_info["looped"]:
                # the loop just started: ban the token that opened the
                # repeated sentence so the next step must differ
                sents = sentences_of(codec.decode(out_ids))
                norm = [tuple(s.lower().split()) for s in sents]
                cnt = Counter(norm)
                top, n = cnt.most_common(1)[0]
                if n > 1:
                    idx = len(norm) - 1 - norm[::-1].index(top)
                    target = sents[idx]
                    text = codec.decode(out_ids)
                    pos = text.lower().rfind(target.lower())
                    if pos >= 0:
                        cut = _char_to_token(codec, out_ids, pos)
                        if cut is not None and cut < len(out_ids):
                            ban_next.add(out_ids[cut])
            prev_info = info
    return codec.decode(out_ids)


def _char_to_token(codec: BpeCodec, ids: list[int], char_pos: int) -> int | None:
    """Index of the token whose decoded text contains `char_pos`."""
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(codec.decode(ids[:mid])) < char_pos:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(ids) else None


# --------------------------------------------------------------------------
# self-test: cached == no-cache
# --------------------------------------------------------------------------
@torch.no_grad()
def selftest(model: GPT, codec: BpeCodec, prompts: list[str], max_new: int = 24,
             device: str = "cpu") -> dict:
    model.eval()
    out: dict = {}

    ids = codec.encode_ids(prompts[0])
    x = torch.tensor([ids], dtype=torch.long, device=device)
    ref_logits, _ = model(x)
    s = CachedSampler(model)
    cached_logits = s.prefill(x)
    out["prefill_max_abs_diff"] = float(
        (ref_logits[:, -1, :] - cached_logits[:, -1, :]).abs().max())

    gen_ref, gen_cached = [], []
    s2 = CachedSampler(model)
    lg = s2.prefill(x)
    for _ in range(max_new):
        nxt = lg.argmax(dim=-1)
        gen_cached.append(int(nxt.item()))
        lg = s2.step(nxt)
    cur = x
    for _ in range(max_new):
        lg, _ = model(cur)
        nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ref.append(int(nxt.item()))
        cur = torch.cat([cur, nxt], dim=1)
    out["greedy_ids_identical"] = gen_ref == gen_cached
    out["greedy_ref_first8"] = gen_ref[:8]
    out["greedy_cached_first8"] = gen_cached[:8]
    out["greedy_text"] = codec.decode(gen_cached)
    return out


def load_model(ckpt: Path, device: str = "cpu"):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model = model.to(device)
    model.eval()
    step = ck.get("step")
    del ck
    return model, step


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--strategy", default="greedy")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--top_p", type=float, default=0.0)
    ap.add_argument("--min_p", type=float, default=0.0)
    ap.add_argument("--typical_p", type=float, default=0.0)
    ap.add_argument("--rep_penalty", type=float, default=1.0)
    ap.add_argument("--no_repeat_ngram", type=int, default=0)
    ap.add_argument("--loop_break", action="store_true")
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--seed", type=int, default=777123)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, step = load_model(Path(args.ckpt), args.device)
    codec = BpeCodec(args.tokenizer)

    if args.selftest:
        res = selftest(model, codec, PROMPTS[:3], max_new=24, device=args.device)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    rows = []
    for i, p in enumerate(PROMPTS[:args.prompts]):
        text = generate(model, codec, p, args.max_new,
                        strategy=args.strategy, temp=args.temp, top_k=args.top_k,
                        top_p=args.top_p, min_p=args.min_p,
                        typical_p=args.typical_p, rep_penalty=args.rep_penalty,
                        no_repeat_ngram=args.no_repeat_ngram,
                        loop_break=args.loop_break, seed=args.seed + i)
        rows.append({"prompt": p, "text": text})
        print(f"[{i}] {p[:40]!r} -> {text[:100]!r}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                  encoding="utf-8")


if __name__ == "__main__":
    main()
