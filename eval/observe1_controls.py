"""
OBSERVE-1 audit: do the demos have to demonstrate the missing composition?

The published Arm C result used 8 random base-10 demos. Random demos almost
always contain at least one chained carry, so they demonstrate the very
operation the query needs. The result was read as "observation teaches the
composition". But base 10 is also in training (capped at 1 carry), and carry
chaining is frequent in the other 14 bases. So a second explanation fits the
same data:

    the demos only identify the base; the composition transfers from the prior.

This script separates those explanations on the same frozen checkpoints, same
queries, same number of demos. Only the demo *content* changes:

  uncapped     8 base-10 demos, each with >=2 carries   (reproduces Arm C)
  capped       8 base-10 demos, each with <=1 carry     (no composition shown)
  wrong        8 uncapped demos with wrong answers      (format, wrong rule)
  cross_base   8 base-12 demos, base-10 query           (other base, same format)
  k0           no demos                                  (deficit reference)
  in_dist      <=1-carry queries, uncapped demos         (skill intact)

If capped ~ uncapped, the demos are selecting a base, not teaching a
composition, and the "observation learns composition" claim must be rewritten.

Usage:
  python eval/observe1_controls.py --limit 300 `
      --ckpts s1337=kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
              s2024=kaggle/out_s2024/dflite/runs/observe1_xfer_s2024/ckpt.pt `
              s7=kaggle/out_s7/dflite/runs/observe1_xfer_s7/ckpt.pt `
      --out runs/observe1_controls.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402

DIGITS = "0123456789ABCDEF"


def fmt(n: int, base: int, width: int) -> str:
    s = ""
    for _ in range(width):
        s = DIGITS[n % base] + s
        n //= base
    return s


def carries(a: int, b: int, base: int, width: int) -> int:
    carry = n = 0
    for i in range(width):
        s = (a // (base ** i)) % base + (b // (base ** i)) % base + carry
        carry = 1 if s >= base else 0
        n += carry
    return n


def pair_with_carries(base: int, width: int, rng: random.Random,
                      min_c: int = 0, max_c: int = 99) -> tuple[int, int]:
    hi = base ** width
    for _ in range(200000):
        a, b = rng.randrange(hi), rng.randrange(hi)
        c = carries(a, b, base, width)
        if min_c <= c <= max_c:
            return a, b
    raise RuntimeError(f"no pair with {min_c}<=carries<={max_c} in base {base}")


def demo_line(a: int, b: int, base: int, width: int, wrong: bool = False) -> str:
    s = a + b
    if wrong:
        s = (s + 1) % (base ** (width + 1))
    return f"{fmt(a, base, width)}+{fmt(b, base, width)}={fmt(s, base, width + 1)}\n"


def build_prompt(condition: str, a: int, b: int, rng: random.Random,
                 width: int = 3, k: int = 8, demos: list[tuple[int, int, int]] | None = None) -> str:
    """demos are (a, b, base) triples so all conditions can share one demo set."""
    if condition == "k0":
        return f"{fmt(a, 10, width)}+{fmt(b, 10, width)}="
    if demos is None:
        raise ValueError("condition needs demos")
    lines = []
    for da, db, dbase in demos:
        lines.append(demo_line(da, db, dbase, width, wrong=(condition == "wrong")))
    return "".join(lines) + f"{fmt(a, 10, width)}+{fmt(b, 10, width)}="


def make_demos(condition: str, rng: random.Random, width: int = 3, k: int = 8) -> list[tuple[int, int, int]]:
    if condition in ("uncapped", "wrong", "in_dist"):
        return [(a, b, 10) for a, b in (pair_with_carries(10, width, rng, min_c=2) for _ in range(k))]
    if condition == "capped":
        return [(a, b, 10) for a, b in (pair_with_carries(10, width, rng, max_c=1) for _ in range(k))]
    if condition == "zeros":
        # Valid base-10 lines that carry no digit or base information at all.
        return [(0, 0, 10) for _ in range(k)]
    if condition == "cross_base":
        return [(a, b, 12) for a, b in (pair_with_carries(12, width, rng, min_c=2) for _ in range(k))]
    raise ValueError(condition)


@torch.no_grad()
def generate(model: GPT, chars: list[str], prompt: str, device: str, max_new: int = 12) -> str:
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i.get("\n")
    ids = [c2i[c] for c in prompt]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.cfg.block_size:])
        nxt = int(torch.argmax(logits[0, -1, :]).item())
        if nxt == newline:
            break
        idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        if idx.shape[1] >= model.cfg.block_size:
            break
    return "".join(i2c[int(i)] for i in idx[0, len(ids):].tolist())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=str, nargs="+", required=True,
                    help="tag=path pairs, e.g. s1337=path/to/ckpt.pt")
    ap.add_argument("--data", type=str, default="data/observe1_xfer")
    ap.add_argument("--conditions", type=str, nargs="+",
                    default=["uncapped", "capped", "wrong", "cross_base", "k0", "in_dist"])
    ap.add_argument("--limit", type=int, default=300, help="queries per condition")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data = Path(args.data)
    hard_rows = [json.loads(l) for l in (data / "test_k8" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hard_rows = [r for r in hard_rows if r["meta"]["carries"] >= 3][: args.limit]
    # The generated test_k* files were all filtered to >=3 carries, so there is
    # no easy split on disk. Build one directly: base-10 queries with <=1 carry.
    easy_rows = []
    easy_rng = random.Random(args.seed + 99)
    while len(easy_rows) < args.limit:
        a, b = easy_rng.randrange(1000), easy_rng.randrange(1000)
        if carries(a, b, 10, 3) <= 1:
            easy_rows.append({"prompt": "", "answer": fmt(a + b, 10, 4),
                              "meta": {"a": a, "b": b, "carries": carries(a, b, 10, 3)}})
    print(f"hard queries (>=3 carries): {len(hard_rows)}   easy queries (<=1 carry): {len(easy_rows)}")

    all_results = {}
    for spec in args.ckpts:
        tag, path = spec.split("=", 1)
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = GPTConfig(**ck["config"])
        model = GPT(cfg).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        chars = ck["chars"]
        print(f"\n=== {tag} === {path} params={model.num_params():,} step={ck.get('step')}")

        seed_rng = random.Random(args.seed)
        results = []
        for cond in args.conditions:
            rng = random.Random(args.seed + 17)
            rows = easy_rows if cond == "in_dist" else hard_rows
            # One shared demo set per condition, so every query sees identical demos.
            demos = None if cond == "k0" else make_demos(cond, rng)
            ok = 0
            ok_base10 = 0
            cross_ok = 0
            samples = []
            for i, r in enumerate(rows):
                a, b = int(r["meta"]["a"]), int(r["meta"]["b"])
                prompt = build_prompt(cond, a, b, rng, demos=demos)
                pred = generate(model, chars, prompt, device)
                good = pred == r["answer"]
                ok += int(good)
                ok_base10 += int(good)
                if cond == "cross_base":
                    # The demos are base 12, so the model reads the query digits in
                    # base 12. Score against the base-12 sum, not the base-10 gold.
                    qa = int(fmt(a, 10, 3), 12)
                    qb = int(fmt(b, 10, 3), 12)
                    target12 = fmt(qa + qb, 12, 4)
                    cross_ok += int(pred == target12)
                if len(samples) < 3:
                    samples.append({"prompt": prompt, "gold": r["answer"], "pred": pred, "ok": good})
            acc = ok / max(1, len(rows))
            cross_acc = cross_ok / max(1, len(rows)) if cond == "cross_base" else None
            demo_carry = "-" if demos is None else f"{sum(carries(x, y, bs, 3) for x, y, bs in demos) / len(demos):.2f}"
            extra = f"   base12_exact {cross_acc:.4f}" if cross_acc is not None else ""
            print(f"  {cond:<12} exact {acc:.4f}{extra}   demo_carries {demo_carry}")
            results.append({"condition": cond, "n": len(rows), "exact": round(acc, 4),
                            "base12_exact": None if cross_acc is None else round(cross_acc, 4),
                            "demo_carries_mean": demo_carry, "samples": samples})
        all_results[tag] = results
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\n=== summary (exact match) ===")
    conds = args.conditions
    print(f"{'seed':<8} " + " ".join(f"{c:>12}" for c in conds))
    for tag, results in all_results.items():
        row = {r["condition"]: r["exact"] for r in results}
        print(f"{tag:<8} " + " ".join(f"{row.get(c, float('nan')):>12.4f}" for c in conds))

    if args.out:
        Path(args.out).write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
