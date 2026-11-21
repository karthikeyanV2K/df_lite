"""
P0.3 evaluator: per-row, carry-2-stratified scoring.

Conditions (same protocol as eval/h4_eval.py, minus the arm-dependent "capped"
control, plus full per-row output):

  k0..k6     correct demos, standard base-10 all-3-carry queries
  k6_wrong   correct operands, wrong demo answers
  k6_zeros   all-zero demos
  indist     the arm's own in-distribution policy, 6 demos
  retention  original OBSERVE-1 2-operand 3-carry test, 8 demos

Every model is scored on the same first `--limit` rows of each split, so the
per-row correctness vectors are aligned across models and can be paired.

Usage:
  python eval/p03_eval.py `
      --ckpts a_s1337=runs/p03_a_s1337/ckpt.pt h6_s1337=runs/h6_cpt_s1337/ckpt.pt `
      --data data/p03_a_xfer --out runs/p03_eval/p03_a_s1337.json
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
from h4_eval import DIGITS, load_rows, rewrite  # noqa: E402


@torch.no_grad()
def predict(model: GPT, c2i: dict, i2c: dict, prompt: str, newline: int | None,
            max_new: int = 6) -> str:
    device = next(model.parameters()).device
    ids = [c2i[c] for c in prompt]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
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


def meta_of(row: dict) -> dict:
    m = row.get("meta", {})
    prof = m.get("carry_profile")
    if prof is None:
        return {"n_carry2": -1, "carries": m.get("carries"), "profile": None}
    return {
        "n_carry2": sum(1 for x in prof if x == 2),
        "carries": sum(1 for x in prof if x > 0),
        "profile": list(prof),
    }


def score_model(model: GPT, chars: list[str], conditions: dict[str, tuple[list[str], list[str], list[dict]]],
                limit: int) -> dict:
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i.get("\n")
    out = {}
    for name, (prompts, answers, rows) in conditions.items():
        n = min(limit, len(prompts))
        correct, preds, metas = [], [], []
        for prompt, answer, row in zip(prompts[:n], answers[:n], rows[:n]):
            pred = predict(model, c2i, i2c, prompt, newline)
            preds.append(pred)
            correct.append(int(pred == answer))
            metas.append(meta_of(row))
        by_c2: dict[str, list[int]] = {}
        for ok, m in zip(correct, metas):
            key = str(m["n_carry2"])
            by_c2.setdefault(key, []).append(ok)
        fmt = 0
        for pred, row in zip(preds, rows[:n]):
            base = row.get("meta", {}).get("base", 10)
            fmt += int(bool(pred) and all(c in DIGITS[:base] for c in pred))
        out[name] = {
            "n": n,
            "exact": round(sum(correct) / n, 4) if n else 0.0,
            "format_ok": round(fmt / n, 4) if n else 0.0,
            "correct": correct,
            "pred": preds,
            "n_carry2": [m["n_carry2"] for m in metas],
            "carries": [m["carries"] for m in metas],
            "profile": [m["profile"] for m in metas],
            "by_n_carry2": {
                k: {"n": len(v), "exact": round(sum(v) / len(v), 4)}
                for k, v in sorted(by_c2.items(), key=lambda kv: int(kv[0]))
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path")
    ap.add_argument("--data", required=True)
    ap.add_argument("--observe1", default="data/observe1_xfer")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--seed", type=int, default=4242, help="demo-rewrite RNG (controls only)")
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)
    tests = {k: load_rows(data / f"test_k{k}" / "test.jsonl") for k in range(7)}
    indist = load_rows(data / "test_indist" / "test.jsonl")
    retention_rows = load_rows(Path(args.observe1) / "test_k8" / "test.jsonl")
    retention_rows = [r for r in retention_rows if r["meta"]["carries"] >= 3]

    rng = random.Random(args.seed)
    conditions: dict[str, tuple[list[str], list[str], list[dict]]] = {}

    def add(name: str, rows: list[dict], mode: str) -> None:
        conditions[name] = (
            [rewrite(r, mode, rng, demo_cap=1) for r in rows],
            [r["answer"] for r in rows],
            rows,
        )

    add("k0", tests[0], "correct")
    for k in range(1, 7):
        add(f"k{k}", tests[k], "correct")
    add("k6_wrong", tests[6], "wrong")
    add("k6_zeros", tests[6], "zeros")
    add("indist", indist, "correct")
    conditions["retention"] = (
        [r["prompt"] for r in retention_rows],
        [r["answer"] for r in retention_rows],
        retention_rows,
    )
    if args.only:
        conditions = {k: v for k, v in conditions.items() if k in args.only}

    out = {
        "data": str(data),
        "limit": args.limit,
        "conditions": list(conditions),
        "models": {},
    }
    for spec in args.ckpts:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        print(f"\n=== {name} === {path} step={ck.get('step')}", flush=True)
        res = score_model(model, ck["chars"], conditions, args.limit)
        for cond, r in res.items():
            print(f"  {cond:<10} exact {r['exact']:.4f}  fmt {r['format_ok']:.3f}  "
                  f"by_c2 {r['by_n_carry2']}", flush=True)
        out["models"][name] = {"path": path, "step": ck.get("step"), "results": res}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
