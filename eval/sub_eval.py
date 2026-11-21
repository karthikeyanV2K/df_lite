"""
Phase-1 evaluator: the subtraction ladder on the common row set.

Every checkpoint is scored on the SAME rows (`data/sub_common`), so every
comparison is paired by row.

Cells
  k0 .. k6             base 10, every column borrows (the held-out composition),
                       k = 0..6 demos, correct demo answers
  strat_b1             the k=6 rows whose QUERY borrow profile is all 1s
  strat_b2             the k=6 rows whose QUERY borrow profile has a 2 in it
  strat_b1_d1          the above, restricted to rows whose DEMO borrow profiles
                       are also all 1s  (pre-registered secondary readout A3)
  strat_b2_d1          the above, restricted to rows whose DEMO borrow profiles
                       are also all 1s  (pre-registered secondary readout A3)
  k6_wrong             the k=6 rows re-rendered with every demo answer off by +1
                       (magnitude + 1 mod B^4, sign unchanged)
  k6_capped            the k=6 rows re-rendered with demos that have at most one
                       borrowing column
  k6_zeros             the k=6 rows re-rendered with all-zero demos
  indist               borrow count <= 1 query, correct demos (registered P7 cell)
  indist_nat           the natural borrow mix, correct demos (secondary A3)
  retention            the original OBSERVE-1 2-operand addition test at k=8
                       (queries with >= 3 carries): the old skill must survive

Greedy, stop at newline, up to 6 new characters -- exactly the registered
generation budget (P1_PREREG.json, design.read.generation): the subtraction
answer field is 5 characters ([sign][d3][d2][d1][d0]) plus a newline, so 6 is
the whole field. A model that does not stop within the field has not answered.

Usage:
  python eval/sub_eval.py `
      --ckpts sub3_cpt_s911=runs/sub3_cpt_s911/ckpt.pt `
      --data data/sub_common --observe1 data/observe1_xfer --limit 500 `
      --out runs/p1_eval/sub3_cpt_s911.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data.gen_sub import borrow_profile, fmt, fmt_answer, n_borrows, parse_line  # noqa: E402
from model.gpt import GPT, GPTConfig  # noqa: E402
from batchgen import generate_greedy  # noqa: E402

LADDER = [f"k{k}" for k in range(7)]
STRATA = ["strat_b1", "strat_b2", "strat_b1_d1", "strat_b2_d1"]
CONTROLS = ["k6_wrong", "k6_capped", "k6_zeros"]
EXTRA = ["indist", "indist_nat", "retention"]
ALL_CELLS = LADDER + STRATA + CONTROLS + EXTRA
KNOWN_CELLS = set(ALL_CELLS)


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def demo_line(x: int, y: int, z: int, base: int, width: int,
              wrong: bool = False, zero: bool = False) -> str:
    """Render one demo line. `wrong` corrupts only the ANSWER, never the operands."""
    if zero:
        return f"{'0' * width}-{('0' * width)}-{('0' * width)}={fmt_answer(0, base, width + 1)}\n"
    r = x - y - z
    if wrong:
        mag = (abs(r) + 1) % (base ** (width + 1))
        ans = ("-" if r < 0 else "0") + fmt(mag, base, width + 1)
    else:
        ans = fmt_answer(r, base, width + 1)
    return (f"{fmt(x, base, width)}-{fmt(y, base, width)}-{fmt(z, base, width)}={ans}\n")


def sample_capped(base: int, width: int, rng: random.Random,
                  max_cols: int = 1) -> tuple[int, int, int]:
    """A triple whose borrow count is <= max_cols (the demo profile control)."""
    hi = base**width
    for _ in range(400_000):
        x, y, z = rng.randrange(hi), rng.randrange(hi), rng.randrange(hi)
        if n_borrows(borrow_profile(x, y, z, base, width)) <= max_cols:
            return x, y, z
    raise RuntimeError("no capped triple")


def rewrite(row: dict, mode: str, rng: random.Random, width: int = 3,
            demo_cap: int = 1) -> str:
    """Rewrite a row's demo lines; the query and the answer are untouched."""
    if mode == "correct":
        return row["prompt"]
    base = row["meta"]["base"]
    lines = row["prompt"].splitlines()
    query = lines[-1]
    out = []
    for line in lines[:-1]:
        x, y, z, _ = parse_line(line, base)
        if mode == "zeros":
            out.append(demo_line(0, 0, 0, base, width, zero=True))
        elif mode == "wrong":
            out.append(demo_line(x, y, z, base, width, wrong=True))
        elif mode == "capped":
            nx, ny, nz = sample_capped(base, width, rng, demo_cap)
            out.append(demo_line(nx, ny, nz, base, width))
        else:
            raise ValueError(mode)
    return "".join(out) + query


def is_b1(row: dict) -> bool:
    return all(v == 1 for v in row["meta"]["borrow_profile"])


def is_b2(row: dict) -> bool:
    return any(v == 2 for v in row["meta"]["borrow_profile"])


def demos_all_one(row: dict) -> bool:
    profs = row["meta"].get("demo_borrow_profiles") or []
    return all(all(v == 1 for v in p) for p in profs)


@torch.no_grad()
def predict(model: GPT, c2i: dict, i2c: dict, prompt: str, newline: int | None,
            max_new: int = 6) -> str:
    device = next(model.parameters()).device
    idx = torch.tensor([[c2i[c] for c in prompt]], dtype=torch.long, device=device)
    out: list[str] = []
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.cfg.block_size:])
        nxt = int(torch.argmax(logits[0, -1, :]).item())
        if nxt == newline:
            break
        out.append(i2c[nxt])
        idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        if idx.shape[1] >= model.cfg.block_size:
            break
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path")
    ap.add_argument("--data", default="data/sub_common")
    ap.add_argument("--observe1", default="data/observe1_xfer")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--demo_cap", type=int, default=1,
                    help="max borrowing columns in the k6_capped demos")
    ap.add_argument("--cells", nargs="+", default=None,
                    help="evaluate only these cells (default: all)")
    ap.add_argument("--seed", type=int, default=20261123,
                    help="seed for the control re-rendering (fixed, so every arm sees "
                         "the same rewritten prompts)")
    ap.add_argument("--batch_size", type=int, default=32,
                    help="greedy generation batch (1 = the old row-by-row path; "
                         "prompts are only batched at equal token length, so the "
                         "outputs are batch-invariant)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)

    tests = {k: load_rows(data / f"test_k{k}" / "test.jsonl")
             for k in range(7) if (data / f"test_k{k}" / "test.jsonl").exists()}
    if 6 not in tests:
        raise SystemExit(f"{data} has no test_k6 rows")
    def maybe(path: Path) -> list[dict]:
        return load_rows(path) if path.exists() else []

    indist = maybe(data / "test_indist" / "test.jsonl")
    indist_nat = maybe(data / "test_indist_nat" / "test.jsonl")
    retention = [r for r in load_rows(Path(args.observe1) / "test_k8" / "test.jsonl")
                 if r["meta"]["carries"] >= 3]

    k6 = tests[6][: args.limit]
    b1 = [r for r in k6 if is_b1(r)]
    b2 = [r for r in k6 if is_b2(r)]
    b1d1 = [r for r in b1 if demos_all_one(r)]
    b2d1 = [r for r in b2 if demos_all_one(r)]

    # The control re-rendering must be identical for every arm, so it is done
    # once, here, with a fixed seed, and shared by all checkpoints.
    rng = random.Random(args.seed)
    prompts: dict[str, list[str]] = {}
    answers: dict[str, list[str]] = {}
    queries: dict[str, list[list[int]]] = {}

    def put(cell: str, rows: list[dict], mode: str = "correct") -> None:
        prompts[cell] = [rewrite(r, mode, rng, demo_cap=args.demo_cap) for r in rows]
        answers[cell] = [r["answer"] for r in rows]
        queries[cell] = [[r["meta"].get("a"), r["meta"].get("b"), r["meta"].get("c"),
                           r["meta"]["base"]] for r in rows]

    for k in sorted(tests):
        put(f"k{k}", tests[k][: args.limit])
    put("strat_b1", b1)
    put("strat_b2", b2)
    put("strat_b1_d1", b1d1)
    put("strat_b2_d1", b2d1)
    put("k6_wrong", k6, "wrong")
    put("k6_capped", k6, "capped")
    put("k6_zeros", k6, "zeros")
    put("indist", indist[: args.limit])
    put("indist_nat", indist_nat[: args.limit])
    put("retention", retention[: args.limit])

    cells = args.cells if args.cells else ALL_CELLS
    cells = [c for c in cells if c in prompts and prompts[c]]
    if not cells:
        raise SystemExit("no known cells selected")
    unknown = [c for c in (args.cells or []) if c not in KNOWN_CELLS]
    if unknown:
        raise SystemExit(f"unknown cells requested: {unknown}")

    out = {
        "data": str(data),
        "observe1": str(args.observe1),
        "limit": args.limit,
        "seed": args.seed,
        "cells": cells,
        "cell_sizes": {c: len(prompts[c]) for c in cells},
        "max_prompt": {c: max((len(p) for p in prompts[c]), default=0) for c in cells},
        "cell_rows": {c: queries[c] for c in cells},
        "models": {},
    }
    print("cell sizes:", out["cell_sizes"])

    for spec in args.ckpts:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        c2i = {c: i for i, c in enumerate(ck["chars"])}
        i2c = {i: c for i, c in enumerate(ck["chars"])}
        newline = c2i.get("\n")
        print(f"\n=== {name} === {path} step={ck.get('step')} vocab={len(ck['chars'])}", flush=True)
        res = {}
        for cell in cells:
            ps, ans = prompts[cell], answers[cell]
            if args.batch_size > 1:
                seqs = [[c2i[c] for c in p] for p in ps]
                outs = generate_greedy(model, seqs, max_new=6, stop_id=newline,
                                       batch_size=args.batch_size)
                preds = ["".join(i2c[t] for t in seq) for seq in outs]
                correct = [int(g == a) for g, a in zip(preds, ans)]
            else:
                preds, correct = [], []
                for p, a in zip(ps, ans):
                    g = predict(model, c2i, i2c, p, newline)
                    preds.append(g)
                    correct.append(int(g == a))
            res[cell] = {"n": len(ps),
                         "exact": round(sum(correct) / len(correct), 4) if correct else None,
                         "correct": correct, "pred": preds}
            print(f"  {cell:<14} exact {res[cell]['exact']}  (n={len(ps)})", flush=True)
        out["models"][name] = {"path": path, "step": ck.get("step"), "results": res}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
