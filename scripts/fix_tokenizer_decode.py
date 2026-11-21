"""
Repair the tokenizer's missing decoder.

The from-scratch BPE was trained with `decoder=None`. For this vocab (plain
character BPE, no byte-level alphabet), `tokenizers` then joins token strings
with a space on decode, which turns

    "The history of Rome"  ->  "The  history of  Rome"

The model's token ids are correct; only rendering is wrong. Two fixes are
possible:

  1. a `Sequence` decoder with no sub-decoders -> concatenation, no separator
  2. decode manually by joining id_to_token outputs

This script proves which one reproduces the source text, then optionally writes
the fix into the JSON. The vocabulary is untouched, so encoding is unchanged and
existing training data stays valid.

Usage:
  python scripts/fix_tokenizer_decode.py --in tokenizer.json --out tokenizer_fixed.json
  python scripts/fix_tokenizer_decode.py --in tokenizer.json --write
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders

SAMPLE = (
    "The history of the Roman Empire was long and complicated.\n"
    "Machine learning is a field of study; it is not magic.\n"
)


def manual_decode(tok: Tokenizer, ids: list[int], eot_id: int | None) -> str:
    parts = []
    for i in ids:
        if eot_id is not None and i == eot_id:
            continue
        parts.append(tok.id_to_token(i) or "")
    return "".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", type=str, required=True)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--write", action="store_true", help="overwrite --in with the fixed decoder")
    args = ap.parse_args()

    src = Path(args.src)
    raw = json.loads(src.read_text(encoding="utf-8"))
    print(f"decoder before: {raw.get('decoder')!r}")

    tok = Tokenizer.from_file(str(src))
    ids = tok.encode(SAMPLE).ids
    before = tok.decode(ids)

    raw["decoder"] = {"type": "Sequence", "decoders": []}
    tmp = src.with_suffix(".decoder_test.json")
    tmp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    patched = Tokenizer.from_file(str(tmp))
    after = patched.decode(ids)
    manual = manual_decode(patched, ids, patched.token_to_id("<|eot|>"))

    print(f"tokens: {len(ids)}")
    print("\n--- decode with decoder=None ---")
    print(repr(before[:120]))
    print("\n--- decode with Sequence([]) ---")
    print(repr(after[:120]))
    print("\n--- manual join ---")
    print(repr(manual[:120]))

    ok_seq = after == SAMPLE
    ok_manual = manual == SAMPLE
    print(f"\nsequence decoder reproduces source: {ok_seq}")
    print(f"manual join reproduces source:      {ok_manual}")

    if args.write:
        if not ok_seq:
            raise SystemExit("refusing to write: Sequence decoder did not round-trip")
        src.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        print(f"wrote fixed decoder into {src}")
    elif args.out:
        Path(args.out).write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.out}")

    tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
