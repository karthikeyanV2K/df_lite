"""Record the DISCARDED C2a arm (the conditional arm as it was first run).

It was produced with a bug in eval/circuit_intervene.py: `prefill(idx,
ablate=None)` and `step(token, ablate=None)` meant "fall back to the
sampler's own ablation set", so the conditional arms - whose entire point is
to ablate ONLY when the repetition trigger fires - were ablated at EVERY
step. C2a as first run is therefore the UNCONDITIONAL top-1 ablation wearing
a conditional arm's name.

It is kept here, not deleted, because the record must show what was thrown
away and why. The arm was re-run after the fix.

Read-only. One-shot.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
src = ROOT / "runs" / "p7" / "C2a.json"
dst_dir = ROOT / "runs" / "p7_discarded"
dst_dir.mkdir(parents=True, exist_ok=True)

if src.exists():
    d = json.loads(src.read_text(encoding="utf-8"))
    a = d["summary"]
    print("the discarded C2a (buggy: it was really the UNCONDITIONAL arm):")
    for k in ("loop_rate", "copy8", "copy12", "sent_share", "max_rep_phrase",
              "distinct_2", "words"):
        print(f"  {k:18s} {a[k]}")
    abl = [r.get("n_ablated_steps") for r in d["rows"]]
    gen = [r.get("n_trigger_steps") for r in d["rows"]]
    print(f"  ablated steps per prompt : {abl}")
    print(f"  trigger steps per prompt : {gen}")
    print()
    print("  the giveaway: n_ablated_steps == n_generated for every prompt, "
          "so the arm was ablated at EVERY step, not only at the trigger "
          "steps.")
    d["discarded_because"] = (
        "BUG: eval/circuit_intervene.py's prefill/step read ablate=None as "
        "'fall back to the sampler's default', so the conditional arms were "
        "ablated at every step. Fixed with an explicit _DEFAULT sentinel "
        "(P7 amendment A2) and re-run.")
    (dst_dir / "C2a_buggy_fallback_semantics.json").write_text(
        json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    src.unlink()
    print(f"\nmoved to {dst_dir / 'C2a_buggy_fallback_semantics.json'} and "
          "removed from runs/p7/")
else:
    print("runs/p7/C2a.json is already gone")
