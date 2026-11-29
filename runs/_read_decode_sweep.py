"""Print the decode-sweep SUMMARY for the craft checkpoint, one line per
strategy, so the analysis can compare A1's copy8 against the decoding fix
with the protocol attached.

Read-only.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
p = ROOT / "data" / "curves" / "decode_sweep_craft.json"
j = json.loads(p.read_text(encoding="utf-8"))
print(f"model={j.get('model')} ckpt={j.get('ckpt')} step={j.get('step')} "
      f"max_new={j.get('max_new')} seed={j.get('seed')} "
      f"n_prompts={j.get('n_prompts')} device={j.get('device')}")
print()
print("=" * 84)
print(f"{'strategy':30s} {'copy8':>8s} {'copy4':>8s} {'sent_sh':>8s} "
      f"{'loop%':>7s} {'dist2':>7s} {'maxrep':>7s}")
print("=" * 84)
for r in j["results"]:
    s = r["summary"]
    print(f"{str(s.get('name')):30s} {s.get('copy8'):8.3f} {s.get('copy4'):8.3f} "
          f"{s.get('sent_share'):8.3f} {s.get('loop_rate', 0) * 100:6.1f}% "
          f"{s.get('distinct_2'):7.3f} {s.get('max_rep_phrase', 0):7.1f}")
print()
print("the raw summary keys:", list(j["results"][0]["summary"].keys()))
