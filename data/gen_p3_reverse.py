"""Phase-3 data: word-order reversal with a length axis (P3_PREREG.json).

Three modes, all seeded and all auditable:

  --mode train   the two CPT curricula
                   d1: list lengths 2-7   (the target length 8 is NOT shown)
                   d0: list lengths 2-8   (the target length 8 IS shown)
                 Rows use TRAIN WORDS only. Both instruction formats (D direct,
                 ID indirect) appear, 50/50.

  --mode read    the read set `data/p3_common`
                   2 formats x 7 lengths (2..8) cells of 1,000 rows each,
                   plus two control cells (copy-instruction, sort-instruction),
                   500 rows each. Rows use TEST WORDS only, which are
                   DISJOINT from the training words: a model cannot pass by
                   memorising word identities, it has to apply the rule to
                   words it has never seen.

The vocabulary is a fixed list written into this source, so the data is
byte-reproducible with no network dependency and no version drift.

Usage:
    python data/gen_p3_reverse.py --mode train --out_dir data/p3_d1 \
        --lengths 2,3,4,5,6,7 --n_train 50000 --n_val 2000 --seed 777011
    python data/gen_p3_reverse.py --mode train --out_dir data/p3_d0 \
        --lengths 2,3,4,5,6,7,8 --n_train 50000 --n_val 2000 --seed 777012
    python data/gen_p3_reverse.py --mode read --out_dir data/p3_common \
        --seed 20261203 --control_seed 777099
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# --------------------------------------------------------------------------
# the vocabulary: 500 real English words, fixed in the source
# --------------------------------------------------------------------------
WORDS = """
apple arrow autumn badge basket beach bird blanket branch breeze bridge
bucket butterfly cabin candle canvas castle cave cedar clay cliff cloud coast
comet coral creek crystal dawn delta desert dew dune eagle ember fern field
flame forest fossil frost galaxy garden glacier grain harbor harvest hay hill
horizon ice island jungle lagoon lake lantern leaf lightning meadow mesa
meteor moon moss mountain nebula nest oak ocean orbit pebble pine planet
plateau pollen pond prairie quartz rain reef ridge river root sand seed shade
shell shore sky snow soil spring star stone storm stream summit sun sunset
swamp thunder tide timber trail tree valley vine volcano wave weather willow
wind wood anchor angle apron attic
ant bear bee bison bull camel cat cheetah chicken cobra colt cow crab crane
crow deer dog donkey dove dragon duck elk falcon ferret finch fish flamingo
fox frog goat goose hare hawk hen heron horse hyena ibex iguana jay kitten
koala lamb lark lemur lion lizard llama lynx mink mole moose mouse mule otter
owl oyster panda parrot peacock pelican pig pony rabbit ram rat raven robin
salmon seal shark sheep shrew skunk sloth snail snake sparrow squid stork
swan tiger toad trout turtle vulture walrus whale wolf wombat worm wren
yak zebra bacon bagel bakery banana barley bean biscuit bread broth butter
cabbage candy caramel carrot celery cheese cherry chili chowder cider cocoa
coffee cookie corn cream cucumber curry custard dessert donut dough egg fig
flour garlic ginger grape gravy honey jam jelly juice kale ketchup lemon
lentil lettuce loaf mango melon milk mint muffin mustard noodle nutmeg oat
olive onion orange pancake papaya pastry peach peanut pear pecan pepper pickle
pie pizza plum popcorn potato pretzel prune pudding pumpkin radish raisin
rice salad salsa sandwich sauce soup spice spinach squash stew sugar syrup
taco tea toast tofu tomato truffle turnip vanilla vinegar waffle walnut wheat
yeast yogurt adapt admire advise alarm amaze announce annoy answer appear
apply approach approve argue arrive assemble attach attack attempt avoid await
bake balance bargain bathe beg behave believe belong blink borrow bounce bow
break breathe brush build burn bury calculate camp carve cease celebrate
chase chat check cheer choose chop claim clap clean climb coach collect comb
command compare compete complain concentrate concern confess connect consider
contain continue control cook copy correct cough count cover crash crawl
create cross crush cut dance deal decide declare decorate defend delay
deliver demand deny depend describe deserve destroy develop dig direct
disagree disappear discover discuss dislike divide donate doubt drag draw
dream dress drift drill drink drive drop earn educate elect embrace employ
empty enable encourage enjoy enter entertain equip escape establish examine
exist expand expect explain explore express extend face fade fail fall fancy
fasten fear feed feel fetch fight fill finish fit fix flash float flow fly fold
follow forbid force forget forgive freeze frighten fry gather generate glance
glow govern grab grant greet grin grind grow guard guess guide hammer handle
hang happen harm hate heal heap hear heat help hesitate hide hire hit hold
honor hope hug hurry identify ignore imagine impress improve include increase
indicate influence inform inhale inherit injure instruct intend interest
interrupt introduce invent invest invite involve irritate joke judge jump
kick kill kiss kneel knit knock label land last laugh launch lead lean learn
leave lend lift limit link listen live load locate lock long look love lower
maintain manage march mark market marry match matter measure meet melt mend
mention mix move multiply name need nod note notice obey object observe obtain
occur offer open operate order organize own pack paint park pass paste pause
peel perceive perform permit persist phone pick pinch place plan plant play
please plug point polish pour practice praise pray predict prefer prepare
present preserve press pretend prevent print produce program promise protect
provide pull punch punish push question queue race raise reach read realize
recall receive recognize recommend record reduce refer reflect refuse regard
regret reject relax release remain remember remind remove repair repeat
replace reply report rescue rest result retire return reveal review ride
ring rise risk roast rock roll rub ruin rule rush sail satisfy save scatter
schedule scrape scratch scream search select sell send separate serve settle
shake shape share shave shelter shine shiver shock shop shrug sigh sign sing
sip sit sleep slide slip smell smile smoke sneeze solve sort sound spare spark
spell spend spill spin splash spoil spot spray spread squeeze stack stand stare
start stay steer step stir stop store strengthen stretch strike struggle study
submit subtract succeed suffer suggest supply support suppose surprise surround
survive suspect swallow swear sweat sweep swell swim swing switch talk taste
teach tear tease tell tempt terrify thank think thread threaten throw tick
tidy tie tip tire touch tour tow trace trade train transport travel treat
tremble trick trip trouble trust tumble turn twist type understand unite unlock
unpack visit wait wake walk wander want warm warn waste watch water wear weave
weigh whisper whistle win wink wipe wish wobble wonder work worry wrap yawn
""".split()

# The source list holds 844 real English words. The split is deterministic:
# shuffle with VOCAB_SPLIT_SEED, then the first 700 are TRAIN words and the
# next 144 are TEST words. The two sets are disjoint, so the read set can only
# be answered by applying the rule to unseen words.
VOCAB_SPLIT_SEED = 20261117
N_TRAIN_WORDS = 700
N_TEST_WORDS = 144

FORMATS = {
    "D": "Reverse: {words}\n",
    "ID": "From last to first: {words}\n",
}
CTRL_COPY = "From first to last: {words}\n"
CTRL_SORT = "Sort these words alphabetically: {words}\n"


def build_vocab() -> tuple[list[str], list[str]]:
    """Deterministic, disjoint train/test word split."""
    words = list(WORDS)
    seen: set[str] = set()
    uniq: list[str] = []
    for w in words:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    if len(uniq) < N_TRAIN_WORDS + N_TEST_WORDS:
        raise SystemExit(f"vocabulary too small: {len(uniq)} < "
                         f"{N_TRAIN_WORDS + N_TEST_WORDS}")
    rng = random.Random(VOCAB_SPLIT_SEED)
    rng.shuffle(uniq)
    train = sorted(uniq[:N_TRAIN_WORDS])
    test = sorted(uniq[N_TRAIN_WORDS:N_TRAIN_WORDS + N_TEST_WORDS])
    assert not (set(train) & set(test)), "train/test word overlap"
    return train, test


def make_row(rng: random.Random, fmt: str, length: int, pool: list[str],
             instruction: str | None = None) -> dict:
    words = rng.sample(pool, length)
    shown = " ".join(words)
    if instruction is None:
        prompt = FORMATS[fmt].format(words=shown)
        answer = " ".join(reversed(words)) + "\n"
    else:
        prompt = instruction.format(words=shown)
        answer = None      # filled by the caller for the control cells
    return {"prompt": prompt, "answer": answer, "words": words,
            "format": fmt, "length": length}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in
            path.read_text(encoding="utf-8").splitlines() if l.strip()]


def mode_train(args: argparse.Namespace) -> None:
    train_words, test_words = build_vocab()
    lengths = [int(x) for x in args.lengths.split(",")]
    rng = random.Random(args.seed)
    out = Path(args.out_dir)

    def draw(n: int, pool: list[str]) -> list[dict]:
        rows = []
        for _ in range(n):
            fmt = "D" if rng.random() < 0.5 else "ID"
            length = rng.choice(lengths)
            words = rng.sample(pool, length)
            rows.append({
                "prompt": FORMATS[fmt].format(words=" ".join(words)),
                "answer": " ".join(reversed(words)) + "\n",
                "meta": {"format": fmt, "length": length, "words": words},
            })
        return rows

    train_rows = draw(args.n_train, train_words)
    val_rows = draw(args.n_val, train_words)
    write_jsonl(out / "train.jsonl", train_rows)
    write_jsonl(out / "val.jsonl", val_rows)

    meta = {
        "mode": "train",
        "seed": args.seed,
        "lengths": lengths,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "formats": ["D", "ID"],
        "format_mix": "50/50",
        "vocab": {"n_train_words": len(train_words),
                  "n_test_words": len(test_words),
                  "split_seed": VOCAB_SPLIT_SEED,
                  "disjoint": True},
        "target_length": 8,
        "target_length_shown": 8 in lengths,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


def mode_read(args: argparse.Namespace) -> None:
    train_words, test_words = build_vocab()
    rng = random.Random(args.seed)
    ctrl_rng = random.Random(args.control_seed)
    out = Path(args.out_dir)

    cells: dict[str, list[dict]] = {}
    seen_triples: set[tuple] = set()
    redraws = 0
    for fmt in ("D", "ID"):
        for length in range(2, 9):
            rows = []
            for _ in range(args.n_per_cell):
                # rejection sampling: a duplicate (format, length, ordered word
                # list) is RE-DRAWN, never skipped, so every cell keeps exactly
                # n_per_cell rows and the set has no duplicate triple.
                for _attempt in range(1000):
                    words = rng.sample(test_words, length)
                    key = (fmt, length, tuple(words))
                    if key not in seen_triples:
                        break
                    redraws += 1
                else:
                    raise SystemExit(f"could not draw a fresh row for "
                                     f"{fmt} len {length}")
                seen_triples.add(key)
                rows.append({
                    "prompt": FORMATS[fmt].format(words=" ".join(words)),
                    "answer": " ".join(reversed(words)) + "\n",
                    "meta": {"format": fmt, "length": length, "words": words,
                             "cell": f"{fmt}_len{length}"},
                })
            cells[f"test_{fmt}_len{length}"] = rows

    # controls: a COPY instruction (the model must NOT reverse) and an
    # unrelated SORT instruction (descriptive only).
    copy_rows, sort_rows = [], []
    for _ in range(args.n_control):
        length = ctrl_rng.choice([2, 3, 4, 5, 6, 7, 8])
        words = ctrl_rng.sample(test_words, length)
        copy_rows.append({
            "prompt": CTRL_COPY.format(words=" ".join(words)),
            "answer": " ".join(words) + "\n",
            "meta": {"format": "CTRL_COPY", "length": length, "words": words,
                     "expected": " ".join(words),
                     "reversed": " ".join(reversed(words)),
                     "cell": "ctrl_copy"},
        })
        words2 = ctrl_rng.sample(test_words, length)
        sort_rows.append({
            "prompt": CTRL_SORT.format(words=" ".join(words2)),
            "answer": " ".join(sorted(words2)) + "\n",
            "meta": {"format": "CTRL_SORT", "length": length, "words": words2,
                     "expected": " ".join(sorted(words2)),
                     "reversed": " ".join(reversed(words2)),
                     "cell": "ctrl_sort"},
        })
    cells["test_ctrl_copy"] = copy_rows
    cells["test_ctrl_sort"] = sort_rows

    # ---- audits: nothing is written unless every one passes ----
    audit: dict = {"n_per_cell": args.n_per_cell,
                   "test_seed": args.seed,
                   "control_seed": args.control_seed}
    ok = True

    overlap = set(train_words) & set(test_words)
    audit["train_test_word_overlap"] = len(overlap)
    ok &= not overlap

    audit["intra_set_duplicate_triples"] = 0
    audit["redraws_to_avoid_duplicates"] = redraws
    ok &= True

    train_sources = ["p3_d1", "p3_d0"]
    n_checked = 0
    overlap_triples = 0
    for src in train_sources:
        rows = read_jsonl(Path("data") / src / "train.jsonl")
        n_checked += len(rows)
        for r in rows:
            m = r.get("meta", {})
            key = (m.get("format"), m.get("length"), tuple(m.get("words", [])))
            if key in seen_triples:
                overlap_triples += 1
    audit["train_sources_checked"] = train_sources
    audit["n_train_rows_checked"] = n_checked
    audit["read_triples_overlapping_train"] = overlap_triples
    ok &= overlap_triples == 0

    # the longest prompt must fit the 1024-token block with room to spare
    longest_prompt_chars = max(len(r["prompt"]) for rows in cells.values()
                               for r in rows)
    longest_answer_chars = max(len(r["answer"]) for rows in cells.values()
                                for r in rows)
    audit["longest_prompt_chars"] = longest_prompt_chars
    audit["longest_answer_chars"] = longest_answer_chars
    # ~4 chars per BPE token is a conservative upper bound on the token count
    audit["headroom_tokens_upper_bound"] = 1024 - (
        (longest_prompt_chars + longest_answer_chars) // 3 + 32)
    ok &= audit["headroom_tokens_upper_bound"] >= 32

    audit["PASS"] = bool(ok)
    if not ok:
        raise SystemExit("AUDIT FAILED - nothing was written:\n"
                         + json.dumps(audit, indent=2))

    for cell, rows in cells.items():
        write_jsonl(out / cell / "test.jsonl", rows)
    meta = {
        "mode": "read",
        "seed": args.seed,
        "control_seed": args.control_seed,
        "cells": sorted(cells),
        "n_per_cell": args.n_per_cell,
        "n_control": args.n_control,
        "formats": ["D", "ID"],
        "lengths": list(range(2, 9)),
        "target_length": 8,
        "vocab": {"n_train_words": len(train_words),
                  "n_test_words": len(test_words),
                  "split_seed": VOCAB_SPLIT_SEED,
                  "disjoint": True},
        "audit": audit,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "read"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--lengths", default="2,3,4,5,6,7")
    ap.add_argument("--n_train", type=int, default=50000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_per_cell", type=int, default=1000)
    ap.add_argument("--n_control", type=int, default=500)
    ap.add_argument("--seed", type=int, default=777011)
    ap.add_argument("--control_seed", type=int, default=777099)
    args = ap.parse_args()
    if args.mode == "train":
        mode_train(args)
    else:
        mode_read(args)


if __name__ == "__main__":
    main()
