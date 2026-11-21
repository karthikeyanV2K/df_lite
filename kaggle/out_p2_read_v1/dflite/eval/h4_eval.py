"""
H4 evaluator: 3-operand addition with a held-out 3-carry composition.

Conditions:
  k0            no demos, 3-carry query
  k1..k6        correct demos, 3-carry query
  k6_wrong      correct operands, wrong demo answers
  k6_capped     demos with <=1 carry
  k6_zeros      all-zero demos
  indist        3-operand <=1-carry query, correct demos
  retention     original OBSERVE-1 2-operand 3-carry test, 8 demos

The base-model control is the same script on the frozen pre-CPT checkpoint.
If base_k6 already scores high, the target was not outside the prior.

Usage:
  python eval/h4_eval.py `
      --ckpts base=kaggle/out/dflite/runs/observe1_xfer_s1337/ckpt.pt `
      --data data/h4_xfer --limit 500 --out runs/h4_base.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model.gpt import GPT, GPTConfig  # noqa: E402
from batchgen import generate_greedy  # noqa: E402

DIGITS = "0123456789ABCDEF"


def fmt(n: int, base: int, width: int) -> str:
    s = ""
    for _ in range(width):
        s = DIGITS[n % base] + s
        n //= base
    return s


def parse_line(line: str, base: int) -> tuple[int, int, int, int]:
    lhs, rhs = line.split("=", 1)
    xs = lhs.split("+")
    return int(xs[0], base), int(xs[1], base), int(xs[2], base), int(rhs, base)


def demo_line(x: int, y: int, z: int, base: int, width: int, wrong: bool = False,
              zero: bool = False) -> str:
    if zero:
        return f"{'0' * width}+{'0' * width}+{'0' * width}={'0' * (width + 1)}\n"
    s = x + y + z
    if wrong:
        s = (s + 1) % (base ** (width + 1))
    return (
        f"{fmt(x, base, width)}+{fmt(y, base, width)}+{fmt(z, base, width)}"
        f"={fmt(s, base, width + 1)}\n"
    )


def carry_count(a: int, b: int, c: int, base: int, width: int) -> int:
    carry = n = 0
    for i in range(width):
        s = (a // (base**i)) % base + (b // (base**i)) % base + (c // (base**i)) % base + carry
        carry = s // base
        n += int(carry > 0)
    return n


def sample_capped(base: int, width: int, rng: random.Random,
                  max_carries: int = 1) -> tuple[int, int, int]:
    hi = base**width
    for _ in range(200_000):
        a, b, c = rng.randrange(hi), rng.randrange(hi), rng.randrange(hi)
        if carry_count(a, b, c, base, width) <= max_carries:
            return a, b, c
    raise RuntimeError("no capped triple")


def rewrite(row: dict, mode: str, rng: random.Random, width: int = 3,
            demo_cap: int = 1) -> str:
    if mode == "correct":
        return row["prompt"]
    base = row["meta"]["base"]
    lines = row["prompt"].splitlines()
    query = lines[-1]
    demos = lines[:-1]
    out = []
    for line in demos:
        if mode == "zeros":
            out.append(demo_line(0, 0, 0, base, width, zero=True))
        elif mode == "wrong":
            a, b, c, _ = parse_line(line, base)
            out.append(demo_line(a, b, c, base, width, wrong=True))
        elif mode == "capped":
            a, b, c = sample_capped(base, width, rng, demo_cap)
            out.append(demo_line(a, b, c, base, width))
        else:
            raise ValueError(mode)
    return "".join(out) + query


@torch.no_grad()
def exact_match_vec(model: GPT, chars: list[str], prompts: list[str],
                    answers: list[str], device: str, limit: int,
                    max_new: int = 6, batch_size: int = 32):
    """Exact-match rate AND the per-row 0/1 vector (for paired tests).

    The vector is what makes a paired McNemar test possible: two checkpoints
    are scored on the SAME rows in the SAME order, so row i of one vector and
    row i of the other are the same question.
    """
    model.eval()
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i.get("\n")
    n = min(limit, len(prompts))
    if batch_size > 1:
        seqs = [[c2i[c] for c in p] for p in prompts[:n]]
        outs = generate_greedy(model, seqs, max_new=max_new, stop_id=newline,
                               batch_size=batch_size)
        preds = ["".join(i2c[t] for t in seq) for seq in outs]
        vec = [int(p == a) for p, a in zip(preds, answers[:n])]
        return (sum(vec) / max(1, n)), vec

    vec = []
    for prompt, answer in zip(prompts[:n], answers[:n]):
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
        pred = "".join(i2c[int(i)] for i in idx[0, len(ids):].tolist())
        vec.append(int(pred == answer))
    return (sum(vec) / max(1, n)), vec


@torch.no_grad()
def exact_match(model: GPT, chars: list[str], prompts: list[str], answers: list[str],
                device: str, limit: int, max_new: int = 6,
                batch_size: int = 32) -> float:
    """Exact-match rate (unchanged behaviour; the vector form is above)."""
    acc, _ = exact_match_vec(model, chars, prompts, answers, device, limit,
                              max_new=max_new, batch_size=batch_size)
    return acc


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path")
    ap.add_argument("--data", type=str, default="data/h4_xfer")
    ap.add_argument("--observe1", type=str, default="data/observe1_xfer")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--demo_cap", type=int, default=1,
                    help="max carries in k6_capped demos (H5 uses 2)")
    ap.add_argument("--only", nargs="+", default=None,
                    help="evaluate only these condition names (pilot use: retention)")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--batch_size", type=int, default=32,
                    help="greedy batch; prompts are bucketed by exact token length, "
                         "so outputs are batch-invariant")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--dump_rows", type=str, default=None,
                    help="write the per-row 0/1 correctness vectors (paired tests)")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data = Path(args.data)
    tests = {k: load_rows(data / f"test_k{k}" / "test.jsonl") for k in range(7)}
    indist = load_rows(data / "test_indist" / "test.jsonl")

    retention_rows = load_rows(Path(args.observe1) / "test_k8" / "test.jsonl")
    retention_rows = [r for r in retention_rows if r["meta"]["carries"] >= 3]
    print(f"retention queries: {len(retention_rows)}")

    rng = random.Random(args.seed)
    conditions: list[tuple[str, list[str], list[str]]] = []

    def add(name: str, rows: list[dict], mode: str, demo_cap: int = 1) -> None:
        conditions.append((name, [rewrite(r, mode, rng, demo_cap=demo_cap) for r in rows],
                           [r["answer"] for r in rows]))

    add("k0", tests[0], "correct")
    for k in range(1, 7):
        add(f"k{k}", tests[k], "correct")
    add("k6_wrong", tests[6], "wrong")
    add("k6_capped", tests[6], "capped", demo_cap=args.demo_cap)
    add("k6_zeros", tests[6], "zeros")
    add("indist", indist, "correct")
    conditions.append(("retention", [r["prompt"] for r in retention_rows],
                       [r["answer"] for r in retention_rows]))

    if args.only:
        conditions = [c for c in conditions if c[0] in args.only]

    results = {}
    row_vectors: dict[str, dict[str, list[int]]] = {}
    for spec in args.ckpts:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = GPTConfig(**ck["config"])
        model = GPT(cfg).to(device)
        model.load_state_dict(ck["model"])
        chars = ck["chars"]
        print(f"\n=== {name} === {path} params={model.num_params():,} step={ck.get('step')}")
        out = {}
        vec_out: dict[str, list[int]] = {}
        for cond, prompts, answers in conditions:
            acc, vec = exact_match_vec(model, chars, prompts, answers, device,
                                       args.limit, batch_size=args.batch_size)
            out[cond] = round(acc, 4)
            vec_out[cond] = vec
            print(f"  {cond:<12} exact {acc:.4f}")
        results[name] = out
        row_vectors[name] = vec_out
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\nReference (pre-registered gates):")
    print("  base_k6 <= 0.20 | cpt_k6 >= 0.80 | cpt_k0 <= 0.20")
    print("  |wrong - correct| <= 0.10 | indist >= 0.80 | retention >= 0.80")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")

    if args.dump_rows:
        # per-row correctness vectors, for the PAIRED tests registered in
        # P2_PREREG.json (McNemar). They are written next to the accuracies so
        # the two can never drift apart.
        p = Path(args.dump_rows)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"limit": args.limit,
                                 "batch_size": args.batch_size,
                                 "seed": args.seed,
                                 "vectors": row_vectors}, indent=2),
                     encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
