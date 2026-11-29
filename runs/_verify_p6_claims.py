"""Two things the analysis needs exactly:

  1. The val-loss comparison at MATCHED steps, not at the registered
     (unmatched) step counts. A0 was truncated at 1452, so the registered G2
     gate compares A1@2000 against A0@1452. At the same step, what did the
     penalty cost? This is read from the arms' own metrics.jsonl, which uses
     the training-time evaluator (eval_every 500, eval_batches 20) - the same
     evaluator, the same data and the same seed for every arm.

  2. The decoding-fix numbers, with their protocol, so the comparison to
     A1's copy8 is stated with the protocol attached.

Read-only.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6"

print("=" * 76)
print("1. VAL LOSS AT MATCHED STEPS (training-time evaluator)")
print("=" * 76)
ev = {}
for arm in ("A0", "A1", "A2", "A3"):
    p = RUNS / arm / "metrics.jsonl"
    if not p.exists():
        continue
    d = {}
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("val_loss") is not None:
            d[r.get("step")] = r["val_loss"]
    ev[arm] = d

steps = sorted(set().union(*[set(d) for d in ev.values()]))
print(f"  {'step':>6s} " + " ".join(f"{a:>9s}" for a in ("A0", "A1", "A2", "A3")))
for s in steps:
    cells = []
    for a in ("A0", "A1", "A2", "A3"):
        v = ev.get(a, {}).get(s)
        cells.append(f"{v:9.4f}" if v is not None else f"{'-':>9s}")
    print(f"  {s:>6d} " + " ".join(cells))

print()
print("  the penalty's cost at MATCHED steps (A1 minus A0):")
for s in steps:
    a0, a1 = ev.get("A0", {}).get(s), ev.get("A1", {}).get(s)
    if a0 is not None and a1 is not None:
        print(f"    step {s:>5d}: {a1:.4f} - {a0:.4f} = {a1 - a0:+.4f} nats")
print()
print("  A0's own trajectory (was it still improving when it was cut off?):")
for s in sorted(ev.get("A0", {})):
    print(f"    step {s:>5d}: {ev['A0'][s]:.4f}")
print()
print("  the REGISTERED G2 comparison (unmatched, because A0 was truncated):")
for arm in ("A0", "A1", "A2", "A3"):
    p = RUNS / arm / "result.json"
    if p.exists():
        r = json.loads(p.read_text(encoding="utf-8"))
        print(f"    {arm}: steps={r.get('steps')}  "
              f"harmonized val_loss={r.get('val_loss'):.4f}")

print()
print("=" * 76)
print("2. THE DECODING FIX (protocol: 20 prompts, max_new 150, seed 777123)")
print("=" * 76)
p = ROOT / "data" / "curves" / "decode_sweep_craft.json"
j = json.loads(p.read_text(encoding="utf-8"))
print("  top-level type:", type(j).__name__,
      "| keys:" , list(j.keys()) if isinstance(j, dict) else f"{len(j)} rows")
if isinstance(j, dict):
    for k, v in j.items():
        if isinstance(v, list):
            print(f"  list under {k!r}: {len(v)} rows; first row keys = "
                  f"{list(v[0].keys()) if v and isinstance(v[0], dict) else v[:1]}")
        elif not isinstance(v, (dict, list)):
            print(f"  {k}: {v}")
