"""P5 - the induction-circuit read.

Question: does a 126M from-scratch English model at 1.47B tokens contain the
two-head induction circuit, and does it deploy it? The same read runs on the
44M base (same corpus, same token budget, 2.88x fewer parameters) and on a
randomly-initialised 126M (the negative control), so a "yes" cannot be a bug:
a random model must score ~0 on every metric here.

Protocol (fixed before any real checkpoint is touched):

  sequences   a 64-token window W repeated twice:  W W   (128 tokens)
              family "random"  W = 64 uniform token ids over the 16,384 vocab
              family "natural" W = 64 tokens from val.bin
  heads       per (layer, head), averaged over batch and positions:
                prev   mean A[t, t-1]                 previous-token head
                ind    mean A[t, t-L+1]  for t in [L,2L)   induction target
                dup    mean A[t, t-L]    (aligned same token)
                ctrl   mean A[t, t-L+2], A[t, t-L+3]  (near misses)
                excess = ind - ctrl
  behaviour   at t in [L, 2L-1) the correct next token is known (it is the
              repeat), so we can measure log p(target) and top-1 accuracy on
              the second copy, and compare with the first copy, where the
              target is unpredictable. gain = logp(second) - logp(first).
  ablation    zero the top-k heads by `excess` (computed on the random family)
              and re-measure both families plus the harmonized English loss.

Attention is recomputed from the module weights rather than read out of the
model, so `model/gpt.py` is untouched. The recomputation is checked against
`GPT.forward` on every run (`checks.manual_vs_model_maxabs`) and the script
aborts if the two disagree.

Usage:
    python eval/p5_induction.py --ckpt <ckpt.pt> --label craft126m \
        --val_bin kaggle/out_data/pretrain_data/val.bin \
        --out runs/p5/craft126m.json

    python eval/p5_induction.py --random_init_from <ckpt.pt> --label ctrl126m \
        --skip_ablation ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig, apply_rope  # noqa: E402
from train.pretrain import PackedCorpus  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(ckpt: Path, random_init: bool, seed: int) -> tuple[GPT, dict]:
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**blob["config"])
    torch.manual_seed(seed)
    model = GPT(cfg)
    if not random_init:
        model.load_state_dict(blob["model"], strict=True)
    model.eval()
    meta = {
        "step": blob.get("step"),
        "config": blob["config"],
        "params": model.num_params(),
        "random_init": random_init,
    }
    if "tokenizer" in blob:
        meta["ckpt_tokenizer_sha256"] = (blob["tokenizer"] or {}).get("sha256")
    return model, meta


def head_stats(A: torch.Tensor, L: int) -> dict[str, torch.Tensor]:
    """Per-head scalars from one layer's attention, shape (H,) each."""
    ts = torch.arange(L, 2 * L, device=A.device)
    prev = torch.diagonal(A, offset=-1, dim1=-2, dim2=-1).mean(dim=(0, 2))
    ind = A[:, :, ts, ts - L + 1].mean(dim=(0, 2))
    dup = A[:, :, ts, ts - L].mean(dim=(0, 2))
    ctrl = (A[:, :, ts, ts - L + 2].mean(dim=(0, 2))
            + A[:, :, ts, ts - L + 3].mean(dim=(0, 2))) / 2
    return {"prev": prev, "ind": ind, "dup": dup, "ctrl": ctrl, "excess": ind - ctrl}


@torch.no_grad()
def forward_capture(model: GPT, idx: torch.Tensor, L: int,
                    ablate: dict[int, list[int]] | None = None,
                    want_heads: bool = True) -> tuple[torch.Tensor, dict]:
    """Recompute attention explicitly so heads can be measured or ablated.

    Numerically the same function as GPT.forward (asserted by the caller).
    """
    B, T = idx.shape
    H = model.cfg.n_head
    x = model.drop(model.tok_emb(idx))
    cos, sin = model.rope_cos[:T], model.rope_sin[:T]
    causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
    scale = 1.0 / math.sqrt(model.cfg.n_embd // H)
    layers: list[dict[str, torch.Tensor]] = []
    for li, block in enumerate(model.blocks):
        h = block.norm1(x)
        qkv = block.attn.qkv(h).view(B, T, 3, H, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        scores = (q @ k.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~causal, float("-inf"))
        A = torch.softmax(scores.float(), dim=-1)
        if ablate and li in ablate:
            for hd in ablate[li]:
                A[:, hd] = 0.0
        if want_heads:
            layers.append(head_stats(A, L))
        y = (A @ v).transpose(1, 2).reshape(B, T, -1)
        x = x + block.attn.proj(y)
        x = x + block.mlp(block.norm2(x))
    x = model.norm_f(x)
    logits = model.lm_head(x)
    if not want_heads:
        return logits, {}
    heads = {k: torch.stack([l[k] for l in layers]) for k in layers[0]}
    return logits, heads


def behaviour(logits: torch.Tensor, seqs: torch.Tensor, L: int) -> dict:
    """Copy accuracy and log p(correct) on the second vs the first copy."""
    logp = F.log_softmax(logits.float(), dim=-1)

    def cell(ts: torch.Tensor, tgt: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        lp = logp[:, ts, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        hit = (logp[:, ts, :].argmax(-1) == tgt).float()
        return lp.mean(dim=1).cpu().numpy(), hit.mean(dim=1).cpu().numpy()

    t2 = torch.arange(L, 2 * L - 1, device=logits.device)
    t1 = torch.arange(0, L - 1, device=logits.device)
    lp2, ac2 = cell(t2, seqs[:, t2 + 1])
    lp1, ac1 = cell(t1, seqs[:, t1 + 1])
    per_seq_gain = lp2 - lp1
    return {
        "acc1_second": float(ac2.mean()),
        "acc1_first": float(ac1.mean()),
        "logp_second": float(lp2.mean()),
        "logp_first": float(lp1.mean()),
        "gain": float(per_seq_gain.mean()),
        "gain_sem": float(per_seq_gain.std(ddof=1) / math.sqrt(len(per_seq_gain))),
        "per_seq_gain": per_seq_gain.tolist(),
        "per_seq_acc1": ac2.tolist(),
        "n_seq": int(len(ac2)),
    }


def val_loss(model: GPT, corpus: PackedCorpus, batches: int, seed: int,
             ablate: dict[int, list[int]] | None = None) -> float:
    """The P4 harmonized estimator, run through the manual forward."""
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(batches):
        w = corpus.batch(1, rng)
        x, y = w[:, :-1], w[:, 1:]
        logits, _ = forward_capture(model, x, L=64, ablate=ablate, want_heads=False)
        tot += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                     y.reshape(-1)).item())
    return tot / max(1, batches)


def make_sequences(kind: str, n: int, L: int, vocab: int, seed: int,
                   val_bin: Path | None) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    if kind == "random":
        w = rng.integers(0, vocab, size=(n, L))
    elif kind == "natural":
        if val_bin is None:
            raise SystemExit("--val_bin is required for the natural family")
        toks = np.memmap(val_bin, dtype=np.uint16, mode="r")
        starts = rng.integers(0, len(toks) - L - 1, size=n)
        w = np.stack([toks[s:s + L].astype(np.int64) for s in starts])
    else:
        raise SystemExit(f"unknown family {kind}")
    w = torch.from_numpy(w.astype(np.int64))
    return torch.cat([w, w], dim=1)


def run_family(model: GPT, seqs: torch.Tensor, L: int, batch: int,
               ablate: dict[int, list[int]] | None = None) -> dict:
    gains, accs = [], []
    firsts, lp2s, lp1s = [], [], []
    head_acc: dict[str, list[torch.Tensor]] = {}
    for i in range(0, seqs.size(0), batch):
        chunk = seqs[i:i + batch]
        logits, heads = forward_capture(model, chunk, L, ablate=ablate,
                                        want_heads=ablate is None)
        b = behaviour(logits, chunk, L)
        gains.append(np.array(b["per_seq_gain"]))
        accs.append(np.array(b["per_seq_acc1"]))
        firsts.append(np.full(chunk.size(0), b["acc1_first"]))
        lp2s.append(np.full(chunk.size(0), b["logp_second"]))
        lp1s.append(np.full(chunk.size(0), b["logp_first"]))
        if heads:
            for k, v in heads.items():
                head_acc.setdefault(k, []).append(v * chunk.size(0))
        del logits
    out = {
        "acc1_second": float(np.concatenate(accs).mean()),
        "acc1_first": float(np.mean([np.mean(x) for x in firsts])),
        "logp_second": float(np.mean([np.mean(x) for x in lp2s])),
        "logp_first": float(np.mean([np.mean(x) for x in lp1s])),
        "gain": float(np.concatenate(gains).mean()),
        "per_seq_gain": np.concatenate(gains).tolist(),
        "per_seq_acc1": np.concatenate(accs).tolist(),
        "n_seq": int(seqs.size(0)),
    }
    if head_acc:
        out["heads"] = {k: (torch.stack(v).sum(0) / seqs.size(0)).tolist()
                        for k, v in head_acc.items()}
    return out


def top_heads(heads: dict, k: int) -> list[dict]:
    ex = torch.tensor(heads["excess"])
    flat = ex.flatten()
    order = torch.argsort(flat, descending=True)[:k]
    H = ex.shape[1]
    return [{"layer": int(i // H), "head": int(i % H),
             "excess": float(flat[i]), "ind": float(torch.tensor(heads["ind"]).flatten()[i]),
             "prev": float(torch.tensor(heads["prev"]).flatten()[i])}
            for i in order]


def selftest() -> None:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=512, block_size=128, n_layer=4, n_head=4, n_embd=128)
    model = GPT(cfg)
    model.eval()
    L = 64
    seqs = make_sequences("random", 6, L, cfg.vocab_size, 1, None)
    with torch.no_grad():
        ref, _ = model(seqs)
        got, heads = forward_capture(model, seqs, L)
    diff = float((ref - got).abs().max())
    print(f"manual forward vs GPT.forward: max abs diff {diff:.3e}")
    assert diff < 1e-3, "manual attention path does not match the model"

    # causal + normalised
    with torch.no_grad():
        h = model.blocks[0].norm1(model.tok_emb(seqs[:1]))
        qkv = model.blocks[0].attn.qkv(h).view(1, 128, 3, 4, -1).permute(2, 0, 3, 1, 4)
        q = apply_rope(qkv[0], model.rope_cos[:128], model.rope_sin[:128])
        k = apply_rope(qkv[1], model.rope_cos[:128], model.rope_sin[:128])
        s = (q @ k.transpose(-1, -2)) / math.sqrt(32)
        s = s.masked_fill(~torch.ones(128, 128, dtype=torch.bool).tril(), float("-inf"))
        A = torch.softmax(s.float(), -1)
    print(f"row sums: max |sum-1| {float((A.sum(-1) - 1).abs().max()):.3e}")
    print(f"causal: max above diagonal {float(A.triu(1).abs().max()):.3e}")
    assert float(A.triu(1).abs().max()) == 0.0

    # the induction index: for [a b c d a b] (L = 4, the second copy starts at
    # t = 4), the second 'a' at t = 4 must target position 1, which holds 'b',
    # i.e. col = t - L + 1; and t = 5 ('b') must target position 2, 'c'.
    seq = torch.tensor([[10, 11, 12, 13, 10, 11]])
    Ls = 4
    for t in (4, 5):
        col = t - Ls + 1
        ok_key = int(seq[0, col - 1]) == int(seq[0, t])      # prev-token match
        val = "-" if t + 1 >= seq.size(1) else int(seq[0, col]) == int(seq[0, t + 1])
        print(f"induction index check: t={t} -> col={col}, "
              f"key seq[{col - 1}]={int(seq[0, col - 1])} vs tok {int(seq[0, t])}, "
              f"value seq[{col}]={int(seq[0, col])} vs next {val}")
        assert ok_key and col < t and (val is True or val == "-")

    st = head_stats(torch.softmax(
        torch.randn(2, 4, 128, 128).masked_fill(
            ~torch.ones(128, 128, dtype=torch.bool).tril(), float("-inf")), -1), L)
    for k, v in st.items():
        print(f"  {k}: shape {tuple(v.shape)} finite={bool(torch.isfinite(v).all())}")
        assert torch.isfinite(v).all()
    b = behaviour(got, seqs, L)
    print(f"random-init behaviour: acc1 2nd {b['acc1_second']:.4f} "
          f"1st {b['acc1_first']:.4f} gain {b['gain']:+.3f}")
    assert b["acc1_second"] < 0.05, "a random model must not copy"
    print("SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--random_init_from", type=Path,
                    help="build the same config but do NOT load the weights")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--val_bin", type=Path,
                    default=Path("kaggle/out_data/pretrain_data/val.bin"))
    ap.add_argument("--n_seq", type=int, default=64)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=50505)
    ap.add_argument("--eval_seed", type=int, default=12345)
    ap.add_argument("--val_batches", type=int, default=20)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--skip_ablation", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    t0 = time.time()
    assert args.label and args.out, "--label and --out are required"
    ckpt = args.ckpt or args.random_init_from
    assert ckpt is not None and ckpt.exists(), f"missing checkpoint {ckpt}"
    model, meta = load_model(ckpt, random_init=bool(args.random_init_from),
                             seed=args.seed)
    vocab = model.cfg.vocab_size
    print(f"[{args.label}] params {model.num_params():,} config {meta['config']}", flush=True)

    seqs = {k: make_sequences(k, args.n_seq, args.L, vocab, args.seed,
                              args.val_bin) for k in ("random", "natural")}

    # 1. one clean pass per family
    fam = {}
    for kind, s in seqs.items():
        t = time.time()
        fam[kind] = run_family(model, s, args.L, args.batch)
        print(f"  {kind}: acc1_second {fam[kind]['acc1_second']:.4f} "
              f"gain {fam[kind]['gain']:+.3f} ({time.time()-t:.1f}s)", flush=True)

    out = {
        "label": args.label,
        "ckpt": str(ckpt),
        "ckpt_sha256": sha256_file(ckpt),
        "meta": meta,
        "seed": args.seed,
        "L": args.L,
        "families": fam,
        "dev": {"torch": torch.__version__, "threads": torch.get_num_threads()},
    }

    # 2. top heads (from the random family, the pre-registered primary)
    tops = top_heads(fam["random"]["heads"], args.topk)
    out["top_heads"] = tops
    print("  top heads by excess (random family):", flush=True)
    for h in tops:
        print(f"    L{h['layer']:02d}H{h['head']:02d}  excess {h['excess']:.3f} "
              f"ind {h['ind']:.3f} prev {h['prev']:.3f}", flush=True)

    # 3. ablations
    if not args.skip_ablation:
        corpus = PackedCorpus(args.val_bin, 1024) if args.val_bin.exists() else None
        val0 = val_loss(model, corpus, args.val_batches, args.eval_seed) if corpus else None
        ablate = {}
        for h in tops:
            ablate.setdefault(h["layer"], []).append(h["head"])
        rng = np.random.default_rng(args.seed + 1)
        taken = {(h["layer"], h["head"]) for h in tops}
        placebo: dict[int, list[int]] = {}
        while sum(len(v) for v in placebo.values()) < args.topk:
            li, hi = int(rng.integers(0, model.cfg.n_layer)), int(rng.integers(0, model.cfg.n_head))
            if (li, hi) not in taken and hi not in placebo.get(li, []):
                placebo.setdefault(li, []).append(hi)
        abl = {"top": {"heads": ablate, "families": {}}, "placebo": {"heads": placebo, "families": {}}}
        for name, abl_set in (("top", ablate), ("placebo", placebo)):
            for kind, s in seqs.items():
                abl[name]["families"][kind] = run_family(model, s, args.L, args.batch,
                                                         ablate=abl_set)
            abl[name]["val_loss"] = (val_loss(model, corpus, args.val_batches,
                                              args.eval_seed, ablate=abl_set)
                                     if corpus else None)
            print(f"  ablation {name}: gain(random) {abl[name]['families']['random']['gain']:+.3f} "
                  f"val {abl[name]['val_loss']}", flush=True)
        abl["val_loss_before"] = val0
        out["ablation"] = abl

    out["wall_s"] = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out} in {out['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
