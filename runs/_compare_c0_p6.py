"""Is P7's control arm BYTE-IDENTICAL to P6's published craft baseline?

The explicit attention path (softmax(QK^T)V) and the model's own SDPA path
are different floating-point summations. If they produce the same greedy
token ids on all 20 prompts, the completions are byte-identical and the
numerical-path difference is exactly ZERO for this checkpoint and this
prompt set - not merely small.

Read-only. One-shot.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

c0 = json.loads((ROOT / "runs" / "p7" / "C0.json").read_text(encoding="utf-8"))
p6 = json.loads((ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6" /
                 "generation.json").read_text(encoding="utf-8"))
craft = p6["models"]["craft"]["rows"]

same_text = 0
diffs = []
for i, (a, b) in enumerate(zip(c0["rows"], craft)):
    if a["text"] == b["text"]:
        same_text += 1
    else:
        diffs.append(i)

print(f"prompts compared          : {min(len(c0['rows']), len(craft))}")
print(f"byte-identical completions: {same_text}")
print(f"differing indices         : {diffs}")
if diffs:
    i = diffs[0]
    a, b = c0["rows"][i]["text"], craft[i]["text"]
    print()
    print("first difference, prompt", i)
    print("  P7 C0 :", repr(a[:220]))
    print("  P6    :", repr(b[:220]))
    # find the first differing character
    n = min(len(a), len(b))
    for j in range(n):
        if a[j] != b[j]:
            print(f"  first differing character at {j}: "
                  f"{a[max(0,j-40):j+40]!r} vs {b[max(0,j-40):j+40]!r}")
            break
    else:
        print(f"  one is a prefix of the other; lengths {len(a)} vs {len(b)}")
