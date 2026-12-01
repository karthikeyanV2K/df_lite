"""Phase-3 read: word-order reversal, D/ID formats, lengths 2-8 (P3_PREREG.json).

Scores one or more checkpoints on the read set `data/p3_common`:
  - 14 task cells: {D, ID} x lengths {2..8}, 500 scored rows each
  - 2 control cells: ctrl_copy (the instruction asks for the list UNCHANGED)
    and ctrl_sort (an unrelated instruction; descriptive only)

Greedy decoding, token-length bucketed (eval/batchgen.py), so no padding mask
is needed on the read path. The tokenizer is the registered BPE one; when a
checkpoint carries a tokenizer sha256 (every arm this phase writes does) it is
VERIFIED against the file, so a read can never silently use a different
tokenizer than the one the model was trained with.

Usage:
    python eval/p3_eval.py \
        --ckpts base=kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt \
        --data data/p3_common --limit 500 --batch_size 16 \
        --tokenizer kaggle/out_data/pretrain_data/tokenizer.json \
        --out runs/p3_eval/base.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))
from batchgen import generate_greedy  # noqa: E402
from model.gpt import GPT, GPTConfig  # noqa: E402
from cpt_bpe import BpeCodec  # noqa: E402

CELLS = ([f"test_{fmt}_len{n}" for fmt in ("D", "ID") for n in range(2, 9)]
         + ["test_ctrl_copy", "test_ctrl_sort"])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(cell_dir: Path, limit: int) -> list[dict]:
    rows = [json.loads(l) for l in
            (cell_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    return rows[:limit]


@torch.no_grad()
def score_checkpoint(name: str, ckpt: Path, data: Path, codec: BpeCodec,
                     limit: int, batch_size: int, device: str,
                     max_new: int, stop_id: int | None,
                     stop_ids: set[int] | None = None) -> dict:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    recorded = ck.get("tokenizer", {}).get("sha256")
    if recorded:
        actual = sha256_file(Path(codec.path))
        if actual != recorded:
            raise SystemExit(f"{name}: tokenizer sha256 mismatch "
                             f"(checkpoint {recorded[:12]}..., file {actual[:12]}...)")

    results: dict[str, dict] = {}
    for cell in CELLS:
        rows = load_rows(data / cell, limit)
        seqs = [codec.encode_ids(r["prompt"]) for r in rows]
        outs = generate_greedy(model, seqs, max_new=max_new, stop_id=stop_id,
                               stop_ids=stop_ids, batch_size=batch_size)
        preds = [codec.decode(o).strip() for o in outs]
        golds = [r["answer"].strip() for r in rows]
        ok = sum(p == g for p, g in zip(preds, golds))
        entry = {"exact": ok / max(1, len(rows)), "n": len(rows),
                 "correct": ok, "pred": preds}
        # the control cells also record the REVERSED output rate: under
        # ctrl_copy the correct behaviour is to copy, so a high reversed rate
        # means the model is ignoring the instruction.
        if rows and "reversed" in rows[0].get("meta", {}):
            rev = [r["meta"]["reversed"].strip() for r in rows]
            entry["reversed_rate"] = sum(p == g for p, g in zip(preds, rev)) / max(1, len(rows))
            entry["reversed_correct"] = sum(p == g for p, g in zip(preds, rev))
        results[cell] = entry
    return {"ckpt": str(ckpt), "step": ck.get("step"),
            "config": ck["config"], "results": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--data", default="data/p3_common")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new", type=int, default=40)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--stop_all_newlines", action="store_true",
                    help="stop generation at ANY token whose decode contains a "
                         "newline, not only the bare newline token (id 1). The "
                         "P3 read ran with this OFF; P4 registers it ON.")
    args = ap.parse_args()

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    tok_path = Path(args.tokenizer)
    if not tok_path.is_absolute():
        tok_path = ROOT / tok_path
    codec = BpeCodec(tok_path)
    stop_id = codec.stop_id("\n")
    if stop_id is None:
        raise SystemExit("the newline is not a single BPE token; the read needs "
                         "an unambiguous stop token")
    stop_ids = None
    if args.stop_all_newlines:
        # P3 post-audit: 217 multi-char tokens contain '\n' and never stop
        # generation, costing 5-10 exact-match points at L8. The gold answers
        # are one line, so the first newline ends the answer however encoded.
        stop_ids = {i for i in range(codec.vocab_size)
                    if "\n" in codec.decode([i])}
        stop_ids.add(stop_id)
    print(f"device={device} tokenizer={tok_path} vocab={codec.vocab_size} "
          f"stop_id={stop_id}"
          + (f" stop_tokens={len(stop_ids)}" if stop_ids
             else " (bare newline only)"), flush=True)

    out: dict = {"meta": {"data": str(args.data), "limit": args.limit,
                          "batch_size": args.batch_size,
                          "tokenizer": str(tok_path),
                          "tokenizer_sha256": codec.sha256(),
                          "stop_id": stop_id, "max_new": args.max_new,
                          "stop_all_newlines": args.stop_all_newlines,
                          "n_stop_tokens": len(stop_ids) if stop_ids else 1,
                          "cells": CELLS},
                 "models": {}}
    for spec in args.ckpts:
        name, _, path = spec.partition("=")
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        print(f"== {name} ==", flush=True)
        out["models"][name] = score_checkpoint(name, p, ROOT / args.data, codec,
                                               args.limit, args.batch_size,
                                               device, args.max_new, stop_id,
                                               stop_ids)
        for cell, r in out["models"][name]["results"].items():
            extra = (f"  reversed {r['reversed_rate']:.3f}"
                     if "reversed_rate" in r else "")
            print(f"  {cell:20s} exact {r['exact']:.4f} ({r['correct']}/{r['n']})"
                  f"{extra}", flush=True)

    if args.out:
        o = ROOT / args.out
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {o}")


if __name__ == "__main__":
    main()
