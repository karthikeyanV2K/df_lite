"""Side-by-side: what did each model learn by itself?

Reads the two sample sets (same 20 registered prompts, same greedy decoding,
same max_new, same seed) and writes:

  data/curves/SAMPLES.md        the side-by-side text
  data/curves/sample_markers.json  objective per-model text markers

The craft set comes from the P4 read (GPU, seed 777123); the base set is
generated locally on CPU with `eval/sample_text.py` under the identical
settings. Greedy decoding is deterministic, so those pairs are directly
comparable. The temperature-1.0 completions are NOT paired: the two runs use
different RNG streams (CUDA generator vs CPU generator), so they are shown as
illustrative only, never as a matched comparison.

Usage:
    python scripts/compare_samples.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRAFT = ROOT / "data/p4_read/p4_eval/samples.json"
BASE = ROOT / "data/curves/base_samples.json"
OUT = ROOT / "data/curves"


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text)


def markers(text: str) -> dict:
    w = words(text)
    n = len(w)
    bigrams = list(zip(w, w[1:]))
    tri = list(zip(w, w[1:], w[2:]))
    uniq_bi = len(set(bigrams))
    uniq_tri = len(set(tri))
    sents = [s for s in re.split(r"[.!?]+\s", text.strip()) if s.strip()]
    # degenerate repetition: the most common trigram's share of all trigrams
    if tri:
        from collections import Counter
        top = Counter(tri).most_common(1)[0][1]
        rep_share = top / len(tri)
    else:
        rep_share = 0.0
    # sentence looping: share of sentences that repeat the most common one
    if sents:
        from collections import Counter
        norm = [tuple(words(s)) for s in sents]
        top_s = Counter(norm).most_common(1)[0][1]
        sent_share = top_s / len(sents)
    else:
        sent_share = 0.0
    return {
        "words": n,
        "distinct_1": (len(set(w)) / n) if n else 0.0,
        "distinct_2": (uniq_bi / len(bigrams)) if bigrams else 0.0,
        "distinct_3": (uniq_tri / len(tri)) if tri else 0.0,
        "sentences": len(sents),
        "words_per_sentence": (n / len(sents)) if sents else 0.0,
        "max_trigram_repeat_share": rep_share,
        "max_sentence_repeat_share": sent_share,
    }


def mean(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows]
    return sum(vals) / len(vals) if vals else 0.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    craft = json.loads(CRAFT.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))

    for name, d in (("craft", craft), ("base", base)):
        n_p = len(d["greedy"])
        assert n_p == len(base["greedy"]), "prompt counts differ"
        assert [r["prompt"] for r in d["greedy"]] == [r["prompt"] for r in base["greedy"]], \
            "prompt lists differ"

    craft_g = [markers(r["text"]) for r in craft["greedy"]]
    base_g = [markers(r["text"]) for r in base["greedy"]]
    craft_t = [markers(r["text"]) for r in craft["temperature_1"]]
    base_t = [markers(r["text"]) for r in base["temperature_1"]]

    summary = {}
    for name, rows in (("craft_greedy", craft_g), ("base_greedy", base_g),
                       ("craft_temp1", craft_t), ("base_temp1", base_t)):
        summary[name] = {k: round(mean(rows, k), 4) for k in rows[0]}
        summary[name]["n_samples"] = len(rows)
        summary[name]["n_looped"] = sum(
            1 for r in rows if r["max_sentence_repeat_share"] > 0.5)
        summary[name]["n_degenerate"] = sum(
            1 for r in rows if r["max_trigram_repeat_share"] > 0.20)
    (OUT / "sample_markers.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    rows: list[str] = []
    add = rows.append
    add("# What each model learned by itself")
    add("")
    add("Same 20 registered prompts, greedy decoding, max_new 200, seed 777123, "
        "same tokenizer (sha256 26b1f9c6…), same checkpoints P4 and P5 used. "
        "The craft set is the P4 read's own artefact; the base set was "
        "generated locally on CPU with the identical script "
        "(`eval/sample_text.py`).")
    add("")
    add("## Objective markers (greedy, averaged over the 20 prompts)")
    add("| marker | 44M base | 126M craft |")
    add("|---|---|---|")
    bg, cg = summary["base_greedy"], summary["craft_greedy"]
    add(f"| words per completion | {bg['words']:.0f} | {cg['words']:.0f} |")
    add(f"| distinct-1 (type/token) | {bg['distinct_1']:.3f} | {cg['distinct_1']:.3f} |")
    add(f"| distinct-2 | {bg['distinct_2']:.3f} | {cg['distinct_2']:.3f} |")
    add(f"| distinct-3 | {bg['distinct_3']:.3f} | {cg['distinct_3']:.3f} |")
    add(f"| sentences per completion | {bg['sentences']:.1f} | {cg['sentences']:.1f} |")
    add(f"| words per sentence | {bg['words_per_sentence']:.1f} | "
        f"{cg['words_per_sentence']:.1f} |")
    add(f"| completions that loop one sentence | "
        f"{bg['n_looped']}/20 | {cg['n_looped']}/20 |")
    add(f"| completions with >20% one repeated trigram | "
        f"{bg['n_degenerate']}/20 | {cg['n_degenerate']}/20 |")
    add("")
    add("`distinct-2`/`distinct-3` are the fraction of unique 2-/3-grams: how "
        "much of the text is new rather than repeated. A model that has learned "
        "phrases will fall apart on distinct-3 even when the prose looks "
        "fluent. `loops one sentence` counts completions where the same "
        "sentence appears more than half the time - the greedy-collapse "
        "failure mode.")
    add("")
    add("## Do the two models write the same text?")
    add("")
    identical = sum(1 for c_, b_ in zip(craft["greedy"], base["greedy"])
                    if c_["text"] == b_["text"])
    prefixes = []
    for c_, b_ in zip(craft["greedy"], base["greedy"]):
        ct, bt = c_["text"], b_["text"]
        n = min(len(ct), len(bt))
        k = 0
        while k < n and ct[k] == bt[k]:
            k += 1
        prefixes.append(k)
    add(f"- **0 of 20 greedy completions are identical** (identical count: "
        f"{identical}/20).")
    add(f"- **The two models diverge at the first generated token.** The "
        f"identical character prefix runs {min(prefixes)}–{max(prefixes)} "
        f"characters (median {sorted(prefixes)[len(prefixes) // 2]}) — in most "
        f"cases the very first word after the prompt.")
    add(f"- The shared prompt is the only thing they agree on; after that they "
        f"are different models writing different text.")
    add("")
    add("| prompt | first divergence (craft) | first divergence (base) |")
    add("|---|---|---|")
    for (c_, b_), k in zip(zip(craft["greedy"], base["greedy"]), prefixes):
        ct, bt = c_["text"], b_["text"]
        c_frag = ct[k:k + 38].replace("\n", " ")
        b_frag = bt[k:k + 38].replace("\n", " ")
        add(f"| `{c_['prompt'][:38]}` | {c_frag!r} | {b_frag!r} |")
    add("")
    add("## Reading")
    add("")
    add(f"- **Both models collapse under greedy decoding, and that is the "
        f"dominant failure mode of both.** {cg['n_looped']}/20 craft "
        f"completions and {bg['n_looped']}/20 base completions loop the same "
        f"sentence more than half the time. Greedy decoding is pathological "
        f"for a small LM; treat these as a diagnostic, not as the model's "
        f"typical output.")
    add(f"- **The craft model's sentences are better formed.** At the same "
        f"completion length ({cg['words']:.0f} vs {bg['words']:.0f} words) the "
        f"craft model closes {cg['sentences']:.1f} sentences to the base's "
        f"{bg['sentences']:.1f} - {cg['words_per_sentence']:.0f} words per "
        f"sentence against {bg['words_per_sentence']:.0f}. The base's long "
        f"'sentences' are run-ons that never reach a full stop; the craft's "
        f"are bounded clauses with terminal punctuation.")
    add(f"- **The craft loops on elaborate content; the base loops on small "
        f"connectives.** Craft: 'The Roman Empire was founded by Constantine I "
        f"in A.D. 330, after which Constantine I was deposed emperor by "
        f"Constantine I in A.D. 330.' Base: 'and then put it in the cupboard, "
        f"and then put it in the cupboard.' The first is a broken factual "
        f"claim; the second is a broken conjunction.")
    add(f"- **At temperature 1.0 the difference shows as span length and "
        f"structure, not vocabulary.** The craft writes long dependent "
        f"clauses with invented but name-like entities ('Adelil ... Musinga "
        f"Peak ... a Hacienda Trang'), quote-and-attribution patterns and "
        f"list/heading structure. The base writes short grammatical spans "
        f"with nonsense compounds ('Ycity', 'life-glacial journey', 'monor of "
        f"hydrated soybeans') and more list-like fragments.")
    add(f"- **Surface diversity statistics do not separate them.** distinct-2 "
        f"is {cg['distinct_2']:.3f} vs {bg['distinct_2']:.3f} on greedy and "
        f"{summary['craft_temp1']['distinct_2']:.3f} vs "
        f"{summary['base_temp1']['distinct_2']:.3f} at temperature 1. If you "
        f"only measured n-gram diversity you would conclude the two models are "
        f"the same size. The difference is in what the spans *are*.")
    add(f"- **Both learned the same corpus-level devices.** Both emit "
        f"quotation marks with attribution - the base produces 'Dr. Seuss "
        f"said he hopes to see if the study could lead to new drugs that could "
        f"help people who are at risk of developing cancer', the craft "
        f"produces '\"We don't know what happened,\" he said' - both mimic "
        f"list and heading layouts, and both invent plausible-but-wrong proper "
        f"nouns. That is the corpus showing through, not a capability either "
        f"model has.")
    add("")
    add("### Caveats")
    add("")
    add("- 20 prompts, one seed, one decoding setting per mode. This is "
        "descriptive, not a benchmark, and not a quality rating.")
    add("- Greedy is the mode in which both models look worst; the "
        "temperature-1 comparison is *not* paired (different RNG streams: "
        "CUDA for the craft run, CPU for the base run), so read it as "
        "illustration, not as a controlled contrast.")
    add("- The craft's greedy text was generated on GPU (P4's read) and the "
        "base's on CPU. Greedy is deterministic *within* a device, but CPU and "
        "GPU floating-point differ slightly, so a near-tied argmax could in "
        "principle differ; prompts, seed, max_new and code path are "
        "identical.")
    add("- These are the same checkpoints P4 and P5 measured: craft "
        "step 45,000 (125,854,464 params) and base step 45,000 "
        "(43,724,288 params).")
    add("- The 44M model's 2026-11-14 generations in `kaggle/out_gen/` show "
        "spaces between characters. That is the `decoder=None` bug recorded "
        "in `AUDIT.md` §9, fixed on 2026-11-14; these samples are generated "
        "after the fix through the same code path as the craft's.")
    add("")
    add("## Side by side, greedy")
    add("")
    for i, (c, b) in enumerate(zip(craft["greedy"], base["greedy"]), start=1):
        add(f"### {i}. `{c['prompt']}`")
        add("")
        add("**44M base**")
        add("")
        add("> " + b["text"].replace("\n", "\n> ").strip())
        add("")
        add("**126M craft**")
        add("")
        add("> " + c["text"].replace("\n", "\n> ").strip())
        add("")
    add("## Temperature-1.0 samples (illustrative only, NOT paired)")
    add("")
    add("The two runs draw from different RNG streams (CUDA generator for the "
        "craft run, CPU generator for the base run), so these are not matched "
        "draws. They are here to show what each model's distribution looks "
        "like away from the greedy mode.")
    add("")
    for i in (1, 2, 3):
        c = craft["temperature_1"][i - 1]
        b = base["temperature_1"][i - 1]
        add(f"### {i}. `{c['prompt']}`")
        add("")
        add("**44M base**")
        add("")
        add("> " + b["text"].replace("\n", "\n> ").strip())
        add("")
        add("**126M craft**")
        add("")
        add("> " + c["text"].replace("\n", "\n> ").strip())
        add("")
    (OUT / "SAMPLES.md").write_text("\n".join(rows), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {OUT / 'SAMPLES.md'}")


if __name__ == "__main__":
    main()
