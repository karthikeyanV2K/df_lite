"""Print P6's registered gates and interpretation table, and the per-arm
artefacts, so the result can be read against the preregistration.

Read-only. Nothing here decides anything; it only prints.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRE = json.loads((ROOT / "P6_PREREG.json").read_text(encoding="utf-8"))
RUNS = ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6"


def show(obj, indent=0):
    pad = " " * indent
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                print(f"{pad}{k}:")
                show(v, indent + 2)
            else:
                print(f"{pad}{k}: {v}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                print(f"{pad}[{i}]")
                show(v, indent + 2)
            else:
                print(f"{pad}- {v}")


print("#" * 72)
print("P6_PREREG.json  -- top-level keys")
print("#" * 72)
print(list(PRE.keys()))
print()

for key in PRE:
    if any(k in key.lower() for k in ("gate", "interpret", "decision")):
        print("#" * 72)
        print(f"KEY: {key}")
        print("#" * 72)
        show(PRE[key])
        print()

print("#" * 72)
print("arm_status.json")
print("#" * 72)
show(json.loads((RUNS / "arm_status.json").read_text(encoding="utf-8")))
print()

for arm in ("A0", "A1", "A2", "A3"):
    p = RUNS / arm / "result.json"
    if p.exists():
        print(f"--- {arm}/result.json ---")
        print(p.read_text(encoding="utf-8").strip())
    m = RUNS / arm / "metrics.jsonl"
    if m.exists():
        lines = [l for l in m.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"    metrics.jsonl: {len(lines)} lines; first={lines[0][:120]}")
        print(f"                    last ={lines[-1][:160]}")
    sp = RUNS / arm / "STOP_AT"
    if sp.exists():
        print(f"    STOP_AT = {sp.read_text().strip()!r}")
    print()
