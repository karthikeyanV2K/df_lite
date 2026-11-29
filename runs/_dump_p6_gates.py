"""Print P6's registered predictions (gates G0-G5) to a file, readably.

Read-only.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRE = json.loads((ROOT / "P6_PREREG.json").read_text(encoding="utf-8"))
out = ROOT / "runs" / "_p6_gates.txt"

rp = PRE["registered_predictions"]
lines = []
if isinstance(rp, dict):
    for k, v in rp.items():
        lines.append(f"### {k}")
        if isinstance(v, dict):
            for kk, vv in v.items():
                lines.append(f"    {kk}: {vv}")
        else:
            lines.append(f"    {v}")
else:
    for i, v in enumerate(rp):
        lines.append(f"### [{i}]")
        if isinstance(v, dict):
            for kk, vv in v.items():
                lines.append(f"    {kk}: {vv}")
        else:
            lines.append(f"    {v}")

lines.append("")
lines.append("### stopping_rule")
sr = PRE.get("stopping_rule")
if isinstance(sr, dict):
    for k, v in sr.items():
        lines.append(f"    {k}: {v}")
else:
    lines.append(f"    {sr}")

out.write_text("\n".join(lines), encoding="utf-8")
print(f"wrote {out} ({len(lines)} lines)")
