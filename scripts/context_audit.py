"""
Context-headroom audit: does any evaluation cell exceed the 128-token block?

This is the check that M3's per-line geometry asserts missed. It found:

  P0.5b  k6:ans_w6      126 tokens -> 2 generation slots   VOID
  P0.5   sch_lead_zero  132 tokens -> 4 tokens over block   INVALID

Both cells' output lengths coincide with the remaining headroom, which is why
they are read as harness caps rather than model decisions.

Writes nothing; prints one line per (family, cell). Run:
  python scripts/context_audit.py

The pass rule uses the longest answer in the battery (4 chars) as required
headroom, so "OK" means a complete answer fits.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

BLOCK = 128

print("=== P0.5b: prompt length at generation start (tokens = chars) ===")
import p05b_eval as B
for fam in ("h5", "h6"):
    for k in B.KS:
        rows = [json.loads(l) for l in
                (ROOT / "data/p05b_geom" / f"{fam}_k{k}" / "test.jsonl")
                .read_text(encoding="utf-8").splitlines()][:600]
        for cond in B.ALL_K + (B.K6_ONLY if k == 6 else []):
            ps = B.build(rows, cond)
            mx = max(len(p) for p in ps)
            status = "OK" if mx + 4 <= BLOCK else f"CAP (slots {BLOCK - mx})"
            print(f"  {fam} k{k} {cond:<10} max_prompt {mx:>3}  headroom {BLOCK-mx:>3}  {status}")

print("\n=== P0.5: prompt length per condition (rebuild from the P0.5 evaluator) ===")
import p05_schema_eval as P
import random
for fam in ("h5", "h6"):
    rows = [json.loads(l) for l in
            (ROOT / "data/p05_schema" / f"test_{fam}" / "test.jsonl")
            .read_text(encoding="utf-8").splitlines()][:600]
    for cond in P.CONDITIONS:
        rng = random.Random(f"20261118:{cond}")
        ps = P.build(rows, cond, rng)
        mx = max(len(p) for p in ps)
        status = "OK" if mx + 4 <= BLOCK else f"CAP (slots {BLOCK - mx})"
        print(f"  {fam} {cond:<16} max_prompt {mx:>3}  headroom {BLOCK-mx:>3}  {status}")
