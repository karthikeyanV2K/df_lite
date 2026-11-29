"""Print the decode-sweep strategies with their repetition metrics, so P7's
design is built on what already exists rather than on memory.

copy8/copy4 are NOT in the sweep's own summary (they come from
data/curves/metric_audit.json), so this prints both and joins them.

Read-only.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CUR = ROOT / "data" / "curves"

audit = {}
p = CUR / "metric_audit.json"
if p.exists():
    j = json.loads(p.read_text(encoding="utf-8"))
    # find the per-strategy dicts
    def walk(o, prefix=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, dict) and "copy8" in v:
                    audit.setdefault(f"{prefix}{k}", {}).update(v)
                else:
                    walk(v, f"{prefix}{k}:")
    walk(j)

p = CUR / "decode_sweep_craft.json"
j = json.loads(p.read_text(encoding="utf-8"))
print(f"=== craft: max_new={j.get('max_new')} n_prompts={j.get('n_prompts')} "
      f"seed={j.get('seed')} ===")
for r in j["results"]:
    s = r["summary"]
    nm = str(s.get("name"))
    a = {}
    for key, blob in audit.items():
        if nm.lower() in key.lower():
            a.update(blob)
    def g(k, default="   -  "):
        v = a.get(k, s.get(k))
        return f"{v:.3f}" if isinstance(v, (int, float)) else default
    print(f"  {nm:26s} loop={s.get('loop_rate', 0) * 100:5.1f}% "
          f"sent={s.get('sent_share'):.3f} copy4={g('copy4')} copy8={g('copy8')} "
          f"dist2={s.get('distinct_2'):.3f} words={s.get('words')}")

print()
print("=== metric_audit.json: the raw per-strategy blocks ===")
if p.exists():
    j = json.loads(p.read_text(encoding="utf-8"))
    print(json.dumps(j, indent=1)[:4000])
