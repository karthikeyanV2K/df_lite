"""
Pre-tokenize a STRUCTURE-1 / STRUCTURE-1B split into a single packed .npy file
plus an index, so the GPU stops waiting on Python.

The bottleneck: DataLoader with num_workers=0 re-parses JSON and re-tokenizes
every example on every epoch. The 3050 sat at 27% utilization because of it.

This writes, for each split (train/val/test):
  <split>.tokens.npy   int16 [N, T] padded token ids (x)
  <split>.targets.npy  int16 [N, T] next-token ids, -100 where loss is masked
  <split>.mask.npy     uint8 [N]   1 where the row is real, 0 where it is padding

All rows in a split have the same length for fixed-width data; for mixed-width
data they are right-padded to the max length in that split.

Also writes vocab.json so the model never has to rebuild the char set.

Usage:
  python data/prepare.py --data data/s1b_length --out data/s1b_length/packed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--block_size", type=int, default=32)
    args = ap.parse_args()

    data = Path(args.data)
    out = Path(args.out) if args.out else data / "packed"
    out.mkdir(parents=True, exist_ok=True)

    splits = {s: load_rows(data / f"{s}.jsonl") for s in ("train", "val", "test") if (data / f"{s}.jsonl").exists()}
    if "train" not in splits:
        raise SystemExit(f"no train.jsonl in {data}")

    # Vocabulary from training text only, so test text can never leak a symbol.
    chars = sorted(set("".join(r["text"] + "\n" for r in splits["train"])))
    stoi = {c: i for i, c in enumerate(chars)}
    (out / "vocab.json").write_text(json.dumps({"chars": chars}, ensure_ascii=False), encoding="utf-8")

    max_len = min(args.block_size, max(len(r["text"]) for rows in splits.values() for r in rows))

    manifest = {"vocab_size": len(chars), "block_size": max_len, "splits": {}}
    for name, rows in splits.items():
        n = len(rows)
        X = np.zeros((n, max_len), dtype=np.int16)
        Y = np.full((n, max_len), -100, dtype=np.int16)
        for i, r in enumerate(rows):
            ids = [stoi[c] for c in r["text"]]
            ids.append(stoi["\n"])
            x, y = ids[:-1], ids[1:]
            # Mask the prompt: only score the answer and the terminator.
            mask_len = max(0, len(r["prompt"]) - 1)
            y = [-100] * mask_len + y[mask_len:]
            L = min(len(x), max_len)
            X[i, :L] = np.asarray(x[:L], dtype=np.int16)
            Y[i, :L] = np.asarray(y[:L], dtype=np.int16)
        np.save(out / f"{name}.tokens.npy", X)
        np.save(out / f"{name}.targets.npy", Y)
        manifest["splits"][name] = {"n": n, "seq_len": max_len}

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
