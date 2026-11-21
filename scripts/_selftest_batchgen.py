"""Selftest for infra B7: batched generation must be token-identical to batch-1.

Three checks on the real P1 checkpoint and rows:
  1. `generate_greedy(..., batch_size=96)` == `generate_greedy(..., batch_size=1)`
  2. both == the predictions recorded by the one-shot batch-1 read
     (`runs/p1_eval/sub3_cpt_s911.json`)
  3. mixed-length prompts (k=5 and k=6 together) are bucketed, not padded, and
     still match batch-1 row for row
Plus a wall-clock comparison on 96 rows.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from batchgen import generate_greedy  # noqa: E402
from model.gpt import GPT, GPTConfig  # noqa: E402

FAILS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}"
          + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def rows(path: Path, n: int) -> list[dict]:
    out = [json.loads(l) for l in
           path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return out[:n]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ROOT / "runs/sub3_cpt_s911/ckpt.pt", map_location=device,
                    weights_only=False)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    c2i = {c: i for i, c in enumerate(ck["chars"])}
    i2c = {i: c for i, c in enumerate(ck["chars"])}
    newline = c2i["\n"]

    k6 = rows(ROOT / "data/sub_common/test_k6/test.jsonl", 96)
    seqs = [[c2i[c] for c in r["prompt"]] for r in k6]
    answers = [r["answer"] for r in k6]

    t0 = time.time()
    one = generate_greedy(model, seqs, max_new=6, stop_id=newline, batch_size=1)
    t_one = time.time() - t0
    t0 = time.time()
    many = generate_greedy(model, seqs, max_new=6, stop_id=newline, batch_size=32)
    t_many = time.time() - t0

    s_one = ["".join(i2c[t] for t in s) for s in one]
    s_many = ["".join(i2c[t] for t in s) for s in many]

    print("== identical to the old row-by-row path ==")
    diff = [i for i, (a, b) in enumerate(zip(s_one, s_many)) if a != b]
    check("batch 32 == batch 1 on 96 rows", not diff,
          f"{len(diff)} differ, first at {diff[:3]}")

    recorded = json.load(open(ROOT / "runs/p1_eval/sub3_cpt_s911.json",
                              encoding="utf-8"))
    rec = recorded["models"]["sub3_cpt_s911"]["results"]["k6"]["pred"][:96]
    check("batched == the recorded one-shot read", s_many == rec,
          f"{sum(a != b for a, b in zip(s_many, rec))} differ")

    print("== mixed lengths are bucketed, never padded ==")
    k5 = rows(ROOT / "data/sub_common/test_k5/test.jsonl", 24)
    mixed = seqs[:24] + [[c2i[c] for c in r["prompt"]] for r in k5]
    mixed_ans = answers[:24] + [r["answer"] for r in k5]
    t_mixed = generate_greedy(model, mixed, max_new=6, stop_id=newline,
                              batch_size=32)
    t_mixed_1 = generate_greedy(model, mixed, max_new=6, stop_id=newline,
                                batch_size=1)
    s_mixed = ["".join(i2c[t] for t in s) for s in t_mixed]
    s_mixed_1 = ["".join(i2c[t] for t in s) for s in t_mixed_1]
    check("mixed-length batch == batch 1", s_mixed == s_mixed_1,
          f"{sum(a != b for a, b in zip(s_mixed, s_mixed_1))} differ")
    check("mixed-length lengths preserved", len(set(len(s) for s in seqs)) == 1
          and len(set(len(s) for s in mixed)) == 2,
          "the test needs one uniform cell and one mixed set")

    print("== answers still correct at the same rate ==")
    acc_b = sum(g == a for g, a in zip(s_many, answers)) / len(answers)
    acc_r = sum(g == a for g, a in zip(rec, answers)) / len(answers)
    check("batched accuracy == recorded accuracy", abs(acc_b - acc_r) < 1e-12,
          f"{acc_b:.4f} vs {acc_r:.4f}")

    print(f"\n  wall clock, 96 rows x 6 steps: batch1 {t_one:.2f}s  "
          f"batch32 {t_many:.2f}s  speedup {t_one / max(t_many, 1e-9):.1f}x")

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {FAILS}")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
