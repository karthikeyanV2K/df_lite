"""Compare the two word-count definitions on the REAL C0 completions, and
compare C0's summary with P6's published craft baseline.

Read-only. One-shot.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]

d = json.loads((ROOT / "runs" / "p7" / "C0.json").read_text(encoding="utf-8"))
rows = d["rows"]
a = sum(len(r["text"].split()) for r in rows) / len(rows)
b = sum(len(re.findall(r"[A-Za-z']+", r["text"])) for r in rows) / len(rows)
print("C0 mean words, text.split()   :", round(a, 2))
print("C0 mean words, p6_eval regex  :", round(b, 2))
print("difference                    :", round(a - b, 2))
print("C0 summary 'words' field      :", d["summary"]["words"])
print()
print("C0 summary vs P6's published craft baseline:")
p6 = json.loads((ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6" /
                 "generation.json").read_text(encoding="utf-8"))
for name, m in p6["models"].items():
    print(f"  P6 {name}")
    for k in ("loop_rate", "copy4", "copy8", "copy12", "sent_share",
              "max_rep_phrase", "distinct_2", "distinct_3", "words"):
        v1 = m["summary"].get(k)
        v2 = d["summary"].get(k)
        print(f"    {k:18s} P6={v1!s:>22s}   P7-C0={v2!s:>22s}")
