"""
Build the 44M language-model pretraining corpus.

Pipeline:
  1. download N parquet shards of FineWeb-Edu sample-10BT (+ optional FineWeb mix)
  2. train a 16k byte-level BPE tokenizer FROM SCRATCH on a sample of that text
  3. tokenize every document, pack token ids into flat uint16 shards
  4. hold out the tail as validation

Design notes:
  - CPU only. This is deliberately GPU-free so it can run on Kaggle without
    touching the weekly GPU quota.
  - Streaming: documents are read in row-group batches and never all held in RAM.
  - Documents are shuffled within each batch before packing, so the corpus is not
    shard-ordered. Training random-crops windows anyway.
  - An explicit <|eot|> token separates documents.
  - Everything is written to out_dir as train.bin / val.bin / tokenizer.json /
    meta.json, ready to be uploaded as a Kaggle Dataset and reused forever.

Usage (Kaggle, CPU notebook, internet on):
  python data/pretrain_data.py --out_dir /kaggle/working/pretrain_data
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

EDU_REPO = "HuggingFaceFW/fineweb-edu"
FW_REPO = "HuggingFaceFW/fineweb"
PREFIX = "sample/10BT/"
EOT = "<|eot|>"


def pick_shards(repo: str, n: int) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo, repo_type="dataset")
    shards = sorted(f for f in files if f.startswith(PREFIX) and f.endswith(".parquet"))
    if not shards:
        raise SystemExit(f"no parquet shards under {PREFIX} in {repo}")
    return shards[:n]


def download(repo: str, shards: list[str], cache: Path) -> list[Path]:
    from huggingface_hub import hf_hub_download

    out = []
    for i, shard in enumerate(shards):
        t0 = time.time()
        p = hf_hub_download(repo, shard, repo_type="dataset", local_dir=str(cache))
        print(f"  downloaded {shard} ({Path(p).stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f}s)", flush=True)
        out.append(Path(p))
    return out


def iter_docs(paths: list[Path], batch_docs: int, seed: int):
    """Yield lists of document strings, shuffled within each yielded batch."""
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    order = list(range(len(paths)))
    rng.shuffle(order)
    pending: list[str] = []
    for idx in order:
        pf = pq.ParquetFile(paths[idx])
        for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
            texts = batch.column("text").to_pylist()
            rng.shuffle(texts)
            pending.extend(texts)
            while len(pending) >= batch_docs:
                yield pending[:batch_docs]
                pending = pending[batch_docs:]
    if pending:
        yield pending


def train_tokenizer(sample_docs: list[str], vocab_size: int, out_path: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,\n"),
        min_frequency=2,
    )
    tok.train_from_iterator(sample_docs, trainer, length=len(sample_docs))
    # This is character-level BPE (no byte-level pre-tokenizer). Without an
    # explicit decoder, tokenizers joins token strings with spaces on decode,
    # so "The history" renders as "The  history". An empty Sequence decoder
    # concatenates instead, which round-trips the source text exactly.
    tok.decoder = decoders.Sequence([])
    tok.save(str(out_path))
    print(f"  tokenizer trained, vocab={tok.get_vocab_size()} -> {out_path}", flush=True)


def pack_corpus(paths: list[Path], tok, eot_id: int, out_train: Path, out_val: Path,
                max_tokens: int, val_tokens: int, batch_docs: int, seed: int) -> dict:
    """Tokenize + pack with streaming writes, so disk never holds two copies.

    Val is the tail of the document stream. Documents are shuffled inside every
    batch, so the tail is a random sample rather than a contiguous slab of one
    shard.
    """
    start = time.time()
    f_train = open(out_train, "wb")
    f_val = open(out_val, "wb")

    n_train, n_val = 0, 0
    n_docs = 0
    buf: list[int] = []

    def append_ids(ids: list[int]) -> None:
        nonlocal n_train, n_val
        buf.extend(ids)
        # flush in ~16 MB chunks
        while len(buf) >= 8_000_000:
            chunk = np.asarray(buf[:8_000_000], dtype=np.uint16)
            if n_val < val_tokens:
                take = min(len(chunk), val_tokens - n_val)
                f_val.write(chunk[:take].tobytes())
                n_val += take
                chunk = chunk[take:]
                if n_val >= val_tokens:
                    print(f"  val complete: {n_val:,} tokens", flush=True)
                    f_val.close()
            if len(chunk) and n_train < max_tokens:
                take = min(len(chunk), max_tokens - n_train)
                f_train.write(chunk[:take].tobytes())
                n_train += take
                if n_train >= max_tokens:
                    print(f"  train complete: {n_train:,} tokens", flush=True)
            buf.clear()
            if n_train >= max_tokens and n_val >= val_tokens:
                return

    train_full = False
    for docs in iter_docs(paths, batch_docs, seed):
        encs = tok.encode_batch(docs)
        ids: list[int] = []
        for e in encs:
            ids.extend(e.ids)
            ids.append(eot_id)
        append_ids(ids)
        n_docs += len(docs)

        if n_docs % 200_000 < batch_docs:
            rate = (n_train + n_val) / max(time.time() - start, 1e-9)
            print(f"  docs={n_docs:,} train={n_train:,} val={n_val:,} tok/s={rate:,.0f}", flush=True)

        if n_train >= max_tokens and n_val >= val_tokens:
            train_full = True
            break

    if buf and n_train < max_tokens:
        chunk = np.asarray(buf, dtype=np.uint16)
        take = min(len(chunk), max_tokens - n_train)
        f_train.write(chunk[:take].tobytes())
        n_train += take
    f_train.close()
    if not f_val.closed:
        f_val.close()

    dt = time.time() - start
    return {
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "documents": int(n_docs),
        "seconds": round(dt, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--cache_dir", type=str, default=None)
    ap.add_argument("--vocab_size", type=int, default=16384)
    ap.add_argument("--n_shards_edu", type=int, default=3)
    ap.add_argument("--n_shards_fw", type=int, default=1, help="FineWeb (non-edu) mix, 0 to disable")
    ap.add_argument("--max_train_tokens", type=int, default=2_000_000_000)
    ap.add_argument("--val_tokens", type=int, default=5_000_000)
    ap.add_argument("--batch_docs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir) if args.cache_dir else out / "_raw"
    cache.mkdir(parents=True, exist_ok=True)

    print("[1/4] downloading shards", flush=True)
    paths: list[Path] = []
    paths += download(EDU_REPO, pick_shards(EDU_REPO, args.n_shards_edu), cache / "edu")
    if args.n_shards_fw > 0:
        try:
            paths += download(FW_REPO, pick_shards(FW_REPO, args.n_shards_fw), cache / "fw")
        except Exception as e:  # mixing is an enhancement, not a requirement
            print(f"  FineWeb mix skipped: {e}", flush=True)
    print(f"  {len(paths)} shards", flush=True)

    print("[2/4] training tokenizer from scratch", flush=True)
    sample: list[str] = []
    for docs in iter_docs(paths, 4000, args.seed):
        sample.extend(docs)
        if sum(len(d) for d in sample) > 120_000_000:
            break
    tok_path = out / "tokenizer.json"
    train_tokenizer(sample, args.vocab_size, tok_path)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    eot_id = tok.token_to_id(EOT)
    if eot_id is None:
        raise SystemExit("EOT token missing from tokenizer")
    del sample

    print("[3/4] tokenizing + packing", flush=True)
    stats = pack_corpus(
        paths, tok, eot_id,
        out / "train.bin", out / "val.bin",
        args.max_train_tokens, args.val_tokens,
        args.batch_docs, args.seed,
    )
    print(f"  {json.dumps(stats)}", flush=True)

    meta = {
        "repo_edu": EDU_REPO,
        "repo_fw": FW_REPO if args.n_shards_fw > 0 else None,
        "n_shards_edu": args.n_shards_edu,
        "n_shards_fw": args.n_shards_fw,
        "vocab_size": int(tok.get_vocab_size()),
        "eot_id": int(eot_id),
        "dtype": "uint16",
        "seed": args.seed,
        **stats,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[4/4] done", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
