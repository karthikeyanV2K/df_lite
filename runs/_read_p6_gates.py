"""Print P6's registered predictions (the gates) exactly as written.

Read-only.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRE = json.loads((ROOT / "P6_PREREG.json").read_text(encoding="utf-8"))

rp = PRE["registered_predictions"]
print("=" * 72)
print("registered_predictions")
print("=" * 72)
if isinstance(rp, dict):
    for k, v in rp.items():
        print(f"\n### {k}")
        if isinstance(v, dict):
            for kk, vv in v.items():
                print(f"   {kk}: {vv}")
        else:
            print(f"   {v}")
else:
    for i, v in enumerate(rp):
        print(f"\n### [{i}]")
        if isinstance(v, dict):
            for kk, vv in v.items():
                print(f"   {kk}: {vv}")
        else:
            print(f"   {v}")

print()
print("=" * 72)
print("design")
print("=" * 72)
d = PRE["design"]
if isinstance(d, dict):
    for k, v in d.items():
        if isinstance(v, list):
            print(f"{k}:")
            for x in v:
                print(f"   - {x}")
        else:
            print(f"{k}: {v}")

print()
print("=" * 72)
print("amendments (must all predate any trained arm)")
print("=" * 72)
for a in PRE.get("amendments", []):
    if isinstance(a, dict):
        print(f"- {a.get('id', '?')}: {a.get('summary', a.get('change', a))}")
    else:
        print(f"- {a}")
