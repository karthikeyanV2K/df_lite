"""
P0.5 evaluator: demo schema + answer-perturbation battery.

Scores the SAME query rows under 17 demo-block conditions. The query line and
the target answer are byte-identical in every condition except the five that
change them by construction (ans_random, ans_shuffled, ans_zeros, sch_ans_w3,
base9_demos - all of which change the DEMO block only; the query is never
touched). Regenerated conditions are deterministic: fixed seeds, row order.

All conditions rewrite each row's OWN demo triples in place, so conditions are
paired by row and by demo operand (except arity2, which drops the third operand,
and base9_demos, which must resample operands to fit base 9).

Usage:
  python eval/p05_schema_eval.py `
      --ckpts h5_s1337=runs/h5_cpt_s1337/ckpt.pt ... `
      --data data/p05_schema --limit 600 --out runs/p05_eval/h5_s1337.json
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
sys.path.insert(0, str(ROOT / "eval"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from h4_eval import DIGITS, fmt, parse_line  # noqa: E402

CONDITIONS = [
    "demo_correct",
    "ans_p1", "ans_m1", "ans_p7", "ans_m7", "ans_p50",
    "ans_random", "ans_shuffled", "ans_zeros",
    "sch_ans_w3", "sch_ans_w5", "sch_no_equals", "sch_arity2",
    "sch_arity2_w5", "sch_scramble_lhs", "sch_lead_zero",
    "base9_demos",
]
PERTURBED_ANSWERS = {"ans_random", "ans_shuffled", "ans_zeros", "sch_ans_w3", "base9_demos"}


def demo_line(x: int, y: int, z: int, s: int, base: int, width: int, sep: str = "=") -> str:
    return (f"{fmt(x, base, width)}+{fmt(y, base, width)}+{fmt(z, base, width)}"
            f"{sep}{fmt(s, base, width + 1)}\n")


def split_row(row: dict) -> tuple[list[tuple], str, int, int]:
    base = row["meta"]["base"]
    width = row["meta"]["width"]
    lines = row["prompt"].splitlines()
    demos = [parse_line(l, base) for l in lines[:-1]]
    return demos, lines[-1], base, width


def build(rows: list[dict], condition: str, rng: random.Random) -> list[str]:
    """Return one prompt per row for the condition."""
    if condition == "demo_correct":
        return [r["prompt"] for r in rows]

    out: list[str] = []
    offsets = {"ans_p1": 1, "ans_m1": -1, "ans_p7": 7, "ans_m7": -7, "ans_p50": 50}

    if condition in offsets:
        for r in rows:
            demos, query, base, width = split_row(r)
            off = offsets[condition]
            block = "".join(
                demo_line(x, y, z, (s + off) % (base ** (width + 1)), base, width)
                for x, y, z, s in demos
            )
            out.append(block + query)
        return out

    if condition == "ans_random":
        for r in rows:
            demos, query, base, width = split_row(r)
            block = "".join(demo_line(x, y, z, rng.randrange(base ** (width + 1)), base, width)
                            for x, y, z, _ in demos)
            out.append(block + query)
        return out

    if condition == "ans_shuffled":
        n = len(rows)
        demo_cache = [split_row(r)[0] for r in rows]
        for i, r in enumerate(rows):
            demos, query, base, width = split_row(r)
            nxt = demo_cache[(i + 1) % n]
            block = "".join(
                demo_line(x, y, z, nxt[j][3] if j < len(nxt) else s, base, width)
                for j, (x, y, z, s) in enumerate(demos)
            )
            out.append(block + query)
        return out

    if condition == "ans_zeros":
        for r in rows:
            demos, query, base, width = split_row(r)
            block = "".join(demo_line(0, 0, 0, 0, base, width) for _ in demos)
            out.append(block + query)
        return out

    if condition == "sch_ans_w3":
        for r in rows:
            demos, query, base, width = split_row(r)
            block = "".join(
                f"{fmt(x, base, width)}+{fmt(y, base, width)}+{fmt(z, base, width)}="
                f"{fmt(s % (base ** width), base, width)}\n"
                for x, y, z, s in demos
            )
            out.append(block + query)
        return out

    if condition == "sch_ans_w5":
        for r in rows:
            demos, query, base, width = split_row(r)
            block = "".join(
                f"{fmt(x, base, width)}+{fmt(y, base, width)}+{fmt(z, base, width)}="
                f"0{fmt(s, base, width + 1)}\n"
                for x, y, z, s in demos
            )
            out.append(block + query)
        return out

    if condition == "sch_no_equals":
        for r in rows:
            demos, query, base, width = split_row(r)
            block = "".join(
                f"{fmt(x, base, width)}+{fmt(y, base, width)}+{fmt(z, base, width)}"
                f"{fmt(s, base, width + 1)}\n"
                for x, y, z, s in demos
            )
            out.append(block + query)
        return out

    if condition == "sch_arity2":
        for r in rows:
            demos, query, base, width = split_row(r)
            block = "".join(
                f"{fmt(x, base, width)}+{fmt(y, base, width)}={fmt(x + y, base, width + 1)}\n"
                for x, y, z, _ in demos
            )
            out.append(block + query)
        return out

    if condition == "sch_arity2_w5":
        # 2-operand demo line at exactly baseline length (16 chars at width 3):
        # 5 + '+' + 5 + '=' + 4 = 16, with values unchanged.
        for r in rows:
            demos, query, base, width = split_row(r)
            block = "".join(
                f"{fmt(x, base, width + 2)}+{fmt(y, base, width + 2)}={fmt(x + y, base, width + 1)}\n"
                for x, y, z, _ in demos
            )
            out.append(block + query)
        return out

    if condition == "sch_scramble_lhs":
        for r in rows:
            demos, query, base, width = split_row(r)
            parts = []
            for x, y, z, s in demos:
                xy = [x, y, z]
                rng.shuffle(xy)
                parts.append(demo_line(xy[0], xy[1], xy[2], s, base, width))
            out.append("".join(parts) + query)
        return out

    if condition == "sch_lead_zero":
        for r in rows:
            demos, query, base, width = split_row(r)
            block = "".join(
                f"{fmt(x, base, width + 1)}+{fmt(y, base, width + 1)}+{fmt(z, base, width + 1)}"
                f"={fmt(s, base, width + 1)}\n"
                for x, y, z, s in demos
            )
            out.append(block + query)
        return out

    if condition == "base9_demos":
        b9, w9 = 9, 3
        for r in rows:
            demos, query, base, width = split_row(r)
            block = ""
            for _ in demos:
                x, y, z = (rng.randrange(b9 ** w9) for _ in range(3))
                block += demo_line(x, y, z, x + y + z, b9, w9)
            out.append(block + query)
        return out

    raise ValueError(condition)


@torch.no_grad()
def predict(model: GPT, c2i: dict, i2c: dict, prompt: str, newline: int | None,
            max_new: int = 6) -> str:
    device = next(model.parameters()).device
    idx = torch.tensor([[c2i[c] for c in prompt]], dtype=torch.long, device=device)
    out = []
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
    ap.add_argument("--data", default="data/p05_schema")
    ap.add_argument("--family", required=True, choices=["h5", "h6"])
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261118, help="condition-rewrite RNG")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)
    rows = [json.loads(l) for l in
            (data / f"test_{args.family}" / "test.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    rows = rows[: args.limit]
    answers = [r["answer"] for r in rows]
    queries = [r["prompt"].splitlines()[-1] for r in rows]

    conditions = {}
    for cond in CONDITIONS:
        rng = random.Random(f"{args.seed}:{cond}")
        prompts = build(rows, cond, rng)
        # M3: query and target must be untouched in every non-declared condition
        q_ok = sum(1 for p, q in zip(prompts, queries) if p.endswith(q))
        conditions[cond] = (prompts, q_ok)

    out = {
        "data": str(data),
        "family": args.family,
        "limit": args.limit,
        "conditions": CONDITIONS,
        "query_preserved": {c: conditions[c][1] for c in CONDITIONS},
        "models": {},
    }

    for spec in args.ckpts:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        c2i = {c: i for i, c in enumerate(ck["chars"])}
        i2c = {i: c for i, c in enumerate(ck["chars"])}
        newline = c2i.get("\n")
        print(f"\n=== {name} ({args.family}) === {path} step={ck.get('step')}", flush=True)
        res = {}
        for cond in CONDITIONS:
            prompts = conditions[cond][0]
            correct, preds = [], []
            for prompt, answer in zip(prompts, answers):
                pred = predict(model, c2i, i2c, prompt, newline)
                preds.append(pred)
                correct.append(int(pred == answer))
            res[cond] = {
                "n": len(prompts),
                "exact": round(sum(correct) / len(correct), 4),
                "correct": correct,
                "pred": preds,
            }
            print(f"  {cond:<16} exact {res[cond]['exact']:.4f}", flush=True)
        out["models"][name] = {"path": path, "step": ck.get("step"), "results": res}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
