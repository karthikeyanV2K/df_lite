"""Cross-check the bug diagnosis: the re-run C1a must reproduce the
DISCARDED (buggy) C2a EXACTLY.

The bug made the conditional arm arithmetically identical to the
unconditional arm of the same head set, because the fallback semantics
ablated the treatment heads at every step. So:

  discarded C2a (buggy) == the unconditional top-1 arm == the new C1a

If the new C1a does NOT match the discarded C2a, the diagnosis of the bug
was wrong and the fix must be re-examined.

Read-only. One-shot.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
P7 = ROOT / "runs" / "p7"
DISC = ROOT / "runs" / "p7_discarded" / "C2a_buggy_fallback_semantics.json"

new_c1a_path = P7 / "C1a.json"
if not new_c1a_path.exists():
    print("runs/p7/C1a.json does not exist yet - nothing to cross-check.")
    raise SystemExit(0)
if not DISC.exists():
    print("the discarded C2a is missing - nothing to cross-check.")
    raise SystemExit(0)

new = json.loads(new_c1a_path.read_text(encoding="utf-8"))
old = json.loads(DISC.read_text(encoding="utf-8"))

print("the discarded C2a (which was really the unconditional top-1 arm):")
a = old["summary"]
for k in ("loop_rate", "copy8", "copy12", "sent_share", "max_rep_phrase",
          "distinct_2", "words"):
    print(f"  {k:18s} {a[k]}")
print()
print("the new C1a (the unconditional top-1 arm, run with the fixed code):")
b = new["summary"]
for k in ("loop_rate", "copy8", "copy12", "sent_share", "max_rep_phrase",
          "distinct_2", "words"):
    print(f"  {k:18s} {b[k]}")
print()

same_text = sum(x["text"] == y["text"] for x, y in zip(old["rows"], new["rows"]))
same_metrics = all(old["summary"][k] == new["summary"][k] for k in a)
print(f"byte-identical completions : {same_text}/20")
print(f"identical summary metrics   : {same_metrics}")
print()
if same_text == 20 and same_metrics:
    print("CONFIRMED: the discarded conditional arm WAS the unconditional arm. "
          "The bug diagnosis is right and the fix changed the conditional "
          "arms only.")
else:
    print("NOT CONFIRMED: the re-run unconditional arm differs from the "
          "discarded conditional arm. The bug diagnosis was WRONG - the fix "
          "must be re-examined before any result is read.")
