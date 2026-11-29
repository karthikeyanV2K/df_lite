"""Print P6a's published no_repeat_4gram numbers, for the P7 R1 comparison.

Read-only. One-shot.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CUR = ROOT / "data" / "curves"

sweep = json.loads((CUR / "decode_sweep_craft.json").read_text(encoding="utf-8"))
audit_path = CUR / "metric_audit.json"
audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

print("=== the P6a craft decode sweep ===")
for r in sweep["results"]:
    s = r["summary"]
    print(f"  {s['name']:20s} loop {s.get('loop_rate', float('nan')):5.1%}  "
          f"sent_share {s.get('sent_share', float('nan')):.3f}  "
          f"d2 {s.get('distinct_2', float('nan')):.3f}  "
          f"words {s.get('words', float('nan')):.0f}")

print()
print("=== copy8 from the metric audit (if present) ===")


def walk(o, prefix=""):
    if isinstance(o, dict):
        if "copy8" in o and isinstance(o.get("copy8"), (int, float)):
            print(f"  {prefix or '(root)':45s} copy8 {o['copy8']:.4f}  "
                  f"loop {o.get('loop_rate', float('nan'))}")
            return
        for k, v in o.items():
            walk(v, f"{prefix}{k}: " if prefix else str(k))


walk(audit)
