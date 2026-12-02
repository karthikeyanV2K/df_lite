"""
Minimal decoder-only Transformer: RMSNorm, RoPE, SwiGLU, tied embeddings.
Designed to run on CPU, a 6GB RTX 3050, or 2x T4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 16
    block_size: int = 64
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.0
    bias: bool = False
    tie_embeddings: bool = True
    z_loss_weight: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10_000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D); cos/sin: (T, D/2)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if pad_mask is None:
            # Fast path, unchanged: no padding is attended, because there is
            # none. This is the exact call the Phase-1/2 reads were made with.
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            # B4: variable-length (BPE) batches. `pad_mask` is (B, T) and True
            # means "real token". A real query never attends to a padded key.
            # A padded query would otherwise have an all-masked row (softmax
            # over nothing -> NaN), so it keeps its own diagonal as a sink;
            # its output is discarded because its target is -100.
            keep = pad_mask.to(torch.bool)[:, None, None, :]          # (B,1,1,T)
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            m = causal[None, None, :, :] & keep                       # (B,1,T,T)
            eye = torch.eye(T, dtype=torch.bool, device=x.device)[None, None]
            m = m | (eye & ~keep)
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=m,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w3 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w2 = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, pad_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = False
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.n_embd // cfg.n_head, cfg.block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                pad_mask: torch.Tensor | None = None):
        """Forward pass.

        `pad_mask` (B, T), True = real token, is optional (infra B4). When it
        is None the attention call is the original unmasked causal call, so
        every checkpoint and every read produced before B4 stays numerically
        identical.
        """
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} > block_size {self.cfg.block_size}")
        x = self.drop(self.tok_emb(idx))
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            # Activation checkpointing (the >300M-on-16GB path, P4 prereg):
            # each block's activations are recomputed in the backward pass.
            # Off by default, so every pre-P4 run is numerically unchanged.
            from torch.utils.checkpoint import checkpoint
            for block in self.blocks:
                x = checkpoint(block, x, cos, sin, pad_mask, use_reentrant=False)
        else:
            for block in self.blocks:
                x = block(x, cos, sin, pad_mask)
        x = self.norm_f(x)
        if targets is None:
            logits = self.lm_head(x)
            return logits, None
        # Training path (targets given): never materialise the full
        # (B, T, vocab) logits tensor. At 16x1024x16384 that tensor is 537 MB
        # in fp16, and the fp32 copies made by cross_entropy and the z-loss
        # add ~2 GB more -- which does not fit beside the activations on a
        # 15 GB T4 (P4 probe v1 OOM at exactly this line). Chunking over
        # flattened positions is numerically the same objective:
        #   CE  = sum of per-chunk sums / count of non-ignored targets
        #   z   = sum of per-chunk lse^2 sums / ALL positions (the original
        #         `(lse**2).mean()` included padding positions too)
        # and the returned logits are None because every caller that passes
        # targets (`_, loss = model(x, y)`) discards them.
        flat_x = x.reshape(-1, x.size(-1))
        tgt = targets.reshape(-1)
        n = flat_x.size(0)
        chunk = 2048
        ce_sum = x.new_zeros((), dtype=torch.float32)
        z_sum = x.new_zeros((), dtype=torch.float32)
        n_valid = 0
        for i in range(0, n, chunk):
            lg = self.lm_head(flat_x[i:i + chunk]).float()
            t = tgt[i:i + chunk]
            ce_sum = ce_sum + F.cross_entropy(lg, t, ignore_index=-100,
                                              reduction="sum")
            n_valid += int((t != -100).sum())
            if self.cfg.z_loss_weight > 0:
                z_sum = z_sum + (torch.logsumexp(lg, dim=-1) ** 2).sum()
        loss = ce_sum / max(1, n_valid)
        if self.cfg.z_loss_weight > 0:
            loss = loss + self.cfg.z_loss_weight * (z_sum / max(1, n))
        return None, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        stop_token: int | None = None,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature <= 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if stop_token is not None and bool((next_id == stop_token).all()):
                break
        return idx
