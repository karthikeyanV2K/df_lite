"""Which repetition metric actually catches the failure?

The decoder sweep's `sent_share` metric splits the completion on sentence
boundaries and asks how much of the text is the most common sentence. On the
Roman Empire prompt that metric reports 0.30 and calls the completion NOT
looped - while the completion plainly repeats a three-sentence unit:

    "The Roman Empire was founded by Constantine I in A.D. 330, after which
     Constantine I was deposed emperor by Constantine I in A.D. 330. <repeats>"

The splitter breaks the unit at "A.D." because it treats every ". " as a
sentence boundary. So the sentence-level metric UNDER-detects the failure the
project is trying to fix, and a sentence-level loop breaker can never fire.

This script compares candidate metrics on data that already exists (the
decoder sweep's completions), so the metric for P6's primary gate is chosen
from measurements rather than from taste. The candidates are all text-level
and need no model:

  copy_k          share of generated word k-grams that repeat an earlier
                  k-gram of the SAME completion
  distinct_k      share of word k-grams that are unique
  sent_share      the sweep's metric (most common sentence's share)
  phrase_loop_k   1 if the completion contains a repeated word k-gram
  max_rep_phrase  the longest repeated word n-gram in the completion
  loop_block      share of the completion's words that belong to a span
                  occurring at least twice

Usage:
    python scripts/metric_audit.py --sweep data/curves/decode_sweep_craft.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from fast_sample import loop_info, sentences_of  # noqa: E402

WORD = re.compile(r"[A-Za-z']+")


def words(text: str) -> list[str]:
    return WORD.findall(text)


def copy_k(text: str, k: int) -> float:
    w = words(text)
    grams = [tuple(w[i:i + k]) for i in range(len(w) - k + 1)]
    if not grams:
        return 0.0
    seen = set()
    reps = 0
    for g in grams:
        if g in seen:
            reps += 1
        else:
            seen.add(g)
    return reps / len(grams)


def distinct_k(text: str, k: int) -> float:
    w = words(text)
    grams = [tuple(w[i:i + k]) for i in range(len(w) - k + 1)]
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


def phrase_loop_k(text: str, k: int) -> bool:
    w = words(text)
    grams = [tuple(w[i:i + k]) for i in range(len(w) - k + 1)]
    return len(grams) != len(set(grams))


def max_rep_phrase(text: str) -> int:
    """Longest word n-gram that occurs at least twice."""
    w = words(text)
    best = 0
    for k in range(min(len(w), 40), 0, -1):
        grams = [tuple(w[i:i + k]) for i in range(len(w) - k + 1)]
        if len(grams) != len(set(grams)):
            best = k
            break
    return best


def loop_block_share(text: str, k: int = 8) -> float:
    """Share of words that lie inside a word k-gram occurring more than once."""
    w = words(text)
    if len(w) < k:
        return 0.0
    cnt = Counter(tuple(w[i:i + k]) for i in range(len(w) - k + 1))
    repeated = {g for g, c in cnt.items() if c > 1}
    if not repeated:
        return 0.0
    covered = set()
    for i in range(len(w) - k + 1):
        if tuple(w[i:i + k]) in repeated:
            covered.update(range(i, i + k))
    return len(covered) / max(1, len(w))


def metrics(text: str) -> dict:
    return {
        "sent_share": loop_info(text)["max_sentence_share"],
        "sents_loop": loop_info(text)["looped"],
        "copy4": copy_k(text, 4),
        "copy6": copy_k(text, 6),
        "copy8": copy_k(text, 8),
        "copy12": copy_k(text, 12),
        "distinct2": distinct_k(text, 2),
        "distinct3": distinct_k(text, 3),
        "phrase_loop6": phrase_loop_k(text, 6),
        "phrase_loop8": phrase_loop_k(text, 8),
        "phrase_loop12": phrase_loop_k(text, 12),
        "max_rep_phrase": max_rep_phrase(text),
        "loop_block8": loop_block_share(text, 8),
        "words": len(words(text)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    all_rows: dict = {}
    for path in args.sweep:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        for res in d["results"]:
            name = f'{d["model"]}:{res["summary"]["name"]}'
            all_rows[name] = [metrics(r["text"]) for r in res["rows"]]

    keys = ["sent_share", "copy4", "copy6", "copy8", "copy12", "distinct2",
            "distinct3", "phrase_loop6", "phrase_loop8", "phrase_loop12",
            "max_rep_phrase", "loop_block8"]
    hdr = f'{"strategy":34s}' + "".join(f'{k:>13s}' for k in keys)
    print(hdr)
    for name, rows in all_rows.items():
        vals = []
        for k in keys:
            v = [r[k] for r in rows]
            vals.append(float(np.mean(v)))
        print(f'{name:34s}' + "".join(f'{v:13.3f}' for v in vals))

    # separation: greedy vs the best sampling strategy, per metric
    print()
    print("separation between greedy and each sampling strategy")
    print(f'{"strategy":34s}' + "".join(f'{k:>13s}' for k in keys))
    greedy = all_rows.get("craft126m:greedy")
    if greedy:
        for name, rows in all_rows.items():
            if name.endswith(":greedy"):
                continue
            deltas = []
            for i, k in enumerate(keys):
                g = float(np.mean([r[k] for r in greedy]))
                a = float(np.mean([r[k] for r in rows]))
                deltas.append(abs(a - g))
            print(f'{name:34s}' + "".join(f'{v:13.3f}' for v in deltas))

    if args.out:
        p = ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False),
                     encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
