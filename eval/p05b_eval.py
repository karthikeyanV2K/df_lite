"""
P0.5b evaluator: geometry dissociation ladder.

Every checkpoint is scored on its own family's rows (H5 on <=2-carry policy,
H6 on natural <=3-carry policy), at four demo counts k in {1,2,3,6}.

Conditions:
  base       the row's own prompt (demo line 16 chars, '=' at 11, answer 4)
  ans_w5     demo answer = one leading '0' + 4 digits (line 17, '=' at 11)
  ans_w6     demo answer = two leading '0' + 4 digits (line 18, '=' at 11)
  ans_w3     k=6 only: demo answer truncated to 3 digits (line 15, '=' at 11)
  arity2_w5  k=6 only: 2-operand demos, operands width 5, answer width 4
             (line 16, '=' at 11) -- the P0.5 fixed-geometry positive control

Operator values are unchanged in ans_w5/ans_w6 (leading zeros do not change the
parsed integer); ans_w3 truncates the value as well as the length.

M2: query line byte-identical in every cell.
M3: programmatic geometry asserts on every rendered prompt.

Usage:
  python eval/p05b_eval.py `
      --ckpts h5_s1337=runs/h5_cpt_s1337/ckpt.pt `
      --data data/p05b_geom --family h5 --limit 600 `
      --out runs/p05b_eval/h5_s1337.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from h4_eval import fmt, parse_line  # noqa: E402

KS = [1, 2, 3, 6]
ALL_K = ["base", "ans_w5", "ans_w6"]
K6_ONLY = ["ans_w3", "arity2_w5"]
# expected (demo-line length, index of '=') per condition at width 3 base 10
EXPECTED = {
    "base": (16, 11),
    "ans_w5": (17, 11),
    "ans_w6": (18, 11),
    "ans_w3": (15, 11),
    "arity2_w5": (16, 11),
}


def split_row(row: dict) -> tuple[list[tuple], str, int, int]:
    base = row["meta"]["base"]
    width = row["meta"]["width"]
    lines = row["prompt"].splitlines()
    demos = [parse_line(l, base) for l in lines[:-1]]
    return demos, lines[-1], base, width


def build(rows: list[dict], condition: str) -> list[str]:
    if condition == "base":
        return [r["prompt"] for r in rows]

    out: list[str] = []
    for r in rows:
        demos, query, base, width = split_row(r)
        if condition == "ans_w5":
            block = "".join(
                f"{fmt(x, base, width)}+{fmt(y, base, width)}+{fmt(z, base, width)}="
                f"0{fmt(s, base, width + 1)}\n"
                for x, y, z, s in demos
            )
        elif condition == "ans_w6":
            block = "".join(
                f"{fmt(x, base, width)}+{fmt(y, base, width)}+{fmt(z, base, width)}="
                f"00{fmt(s, base, width + 1)}\n"
                for x, y, z, s in demos
            )
        elif condition == "ans_w3":
            block = "".join(
                f"{fmt(x, base, width)}+{fmt(y, base, width)}+{fmt(z, base, width)}="
                f"{fmt(s % (base ** width), base, width)}\n"
                for x, y, z, s in demos
            )
        elif condition == "arity2_w5":
            block = "".join(
                f"{fmt(x, base, width + 2)}+{fmt(y, base, width + 2)}"
                f"={fmt(x + y, base, width + 1)}\n"
                for x, y, z, _ in demos
            )
        else:
            raise ValueError(condition)
        out.append(block + query)
    return out


def geometry_check(prompts: list[dict], condition: str) -> dict:
    """M3: every demo line must have the registered length and '=' offset."""
    want_len, want_eq = EXPECTED[condition]
    n_pass = 0
    first_fail = None
    for r in prompts:
        ok = True
        for line in r["prompt"].splitlines()[:-1]:
            if len(line) != want_len or line.find("=") != want_eq:
                ok = False
                if first_fail is None:
                    first_fail = {"line": line, "len": len(line), "eq": line.find("=")}
                break
        n_pass += int(ok)
    return {"n": len(prompts), "n_pass": n_pass, "expected_len": want_len,
            "expected_eq": want_eq, "first_fail": first_fail}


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
    ap.add_argument("--data", default="data/p05b_geom")
    ap.add_argument("--family", required=True, choices=["h5", "h6"])
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)

    cells: dict[str, list[dict]] = {}
    for k in KS:
        rows = [json.loads(l) for l in
                (data / f"{args.family}_k{k}" / "test.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        cells[f"k{k}"] = rows[: args.limit]

    prompts: dict[str, list[str]] = {}
    geometry: dict[str, dict] = {}
    query_ok: dict[str, int] = {}
    for k in KS:
        rows = cells[f"k{k}"]
        queries = [r["prompt"].splitlines()[-1] for r in rows]
        conds = ALL_K + (K6_ONLY if k == 6 else [])
        for cond in conds:
            key = f"k{k}:{cond}"
            ps = build(rows, cond)
            prompts[key] = ps
            geometry[key] = geometry_check([{"prompt": p} for p in ps], cond)
            query_ok[key] = sum(1 for p, q in zip(ps, queries) if p.endswith(q))

    out = {
        "data": str(data),
        "family": args.family,
        "limit": args.limit,
        "ks": KS,
        "cells": list(prompts),
        "query_preserved": query_ok,
        "geometry": geometry,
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
        for k in KS:
            answers = [r["answer"] for r in cells[f"k{k}"]]
            conds = ALL_K + (K6_ONLY if k == 6 else [])
            for cond in conds:
                key = f"k{k}:{cond}"
                correct, preds = [], []
                for prompt, answer in zip(prompts[key], answers):
                    pred = predict(model, c2i, i2c, prompt, newline)
                    preds.append(pred)
                    correct.append(int(pred == answer))
                res[key] = {
                    "n": len(prompts[key]),
                    "exact": round(sum(correct) / len(correct), 4),
                    "correct": correct,
                    "pred": preds,
                }
                print(f"  {key:<18} exact {res[key]['exact']:.4f}", flush=True)
        out["models"][name] = {"path": path, "step": ck.get("step"), "results": res}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
