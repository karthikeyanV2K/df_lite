"""What DID change, and what did not?

Reads the P7 arm files and prints, for each arm:
  - how many completions are byte-identical to the control
  - for the primary arm, the two prompts whose completions changed most,
    with the control's text and the arm's text side by side
  - the per-prompt copy8 deltas, sorted

Read-only. One-shot.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
P7 = ROOT / "runs" / "p7"

ctl = json.loads((P7 / "C0.json").read_text(encoding="utf-8"))
ctl_rows = ctl["rows"]

for name in ("C1a", "C1b", "C1c", "C2a", "C2b", "C2c",
             "C3a", "C3b", "C3c", "R1"):
    p = P7 / f"{name}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d["rows"]
    same = sum(a["text"] == b["text"] for a, b in zip(ctl_rows, rows))
    deltas = [b["copy8"] - a["copy8"] for a, b in zip(ctl_rows, rows)]
    order = sorted(range(len(rows)), key=lambda i: deltas[i])
    print(f"=== {name} ({d['kind']}, set={d['head_set_name']}, "
          f"trigger_k={d['trigger_k']}) ===")
    print(f"  byte-identical to C0 : {same}/20")
    print(f"  copy8 delta          : mean {sum(deltas)/len(deltas):+.3f}  "
          f"min {min(deltas):+.3f}  max {max(deltas):+.3f}")
    print(f"  prompts that got WORSE: {sum(1 for x in deltas if x > 0)}   "
          f"BETTER: {sum(1 for x in deltas if x < 0)}   "
          f"same: {sum(1 for x in deltas if x == 0)}")
    if name == "C1b":
        print()
        for i in order[:2] + order[-2:]:
            print(f"  --- prompt {i}  copy8 {ctl_rows[i]['copy8']:.3f} -> "
                  f"{rows[i]['copy8']:.3f}  (delta {deltas[i]:+.3f})  "
                  f"looped {ctl_rows[i]['looped']} -> {rows[i]['looped']}")
            print(f"      C0 : {ctl_rows[i]['text'][:170]!r}")
            print(f"      {name}: {rows[i]['text'][:170]!r}")
    print()

# the trigger's eagerness, measured on the real arms
print("=== the trigger's eagerness (the conditional arms) ===")
for name in ("C2a", "C2b", "C2c"):
    p = P7 / f"{name}.json"
    if not p.exists():
        continue
    rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
    tr = [r.get("n_trigger_steps", 0) for r in rows]
    ab = [r.get("n_ablated_steps", 0) for r in rows]
    gen = [r.get("ids") and len(r["ids"]) for r in rows]
    first = [r.get("first_trigger_step") for r in rows]
    print(f"  {name}: trigger steps {tr}")
    print(f"       ablated steps {ab}")
    print(f"       first trigger step {first}")
    ok = all(t == a for t, a in zip(tr, ab))
    less = all((a < g) for a, g in zip(ab, gen))
    print(f"       ablated == trigger everywhere: {ok};  "
          f"ablated < generated everywhere: {less}")
