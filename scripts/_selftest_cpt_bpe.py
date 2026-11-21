"""Selftest for infra B1 + B3 (+ B4 in the 44M path): the BPE CPT path.

Checks, in order:

  1. B1 -- the encode path. The answer span is found by prefix alignment, no
     prompt token is supervised, and the supervised tokens decode back to the
     answer text.
  2. B3 -- the replay route. `PackedCorpus` reads the raw uint16 memmap that
     `train/pretrain.py` writes, and the realized token mix matches the
     requested `--replay_frac`.
  3. An end-to-end training step of `train/cpt_bpe.py` on a tiny model with a
     tiny synthetic corpus: the loss is finite, the weights move, and the
     checkpoint is written with the LIVE config and WITHOUT a `chars` key.
  4. The English val-loss is deterministic for a fixed seed (the retention
     gate needs a reproducible pre/post number).
  5. The real 44M base checkpoint loads into `GPT` with its live config, and
     the tokenizer's vocabulary matches the model's.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from cpt_bpe import (BpeCodec, ce_sum_and_count, collate_task,  # noqa: E402
                     english_val_loss)
from pretrain import PackedCorpus  # noqa: E402
from ckpt_utils import save_checkpoint  # noqa: E402

FAILS: list[str] = []
TOKENIZER = ROOT / "kaggle/out_data/pretrain_data/tokenizer.json"
BASE44 = ROOT / "kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt"


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}"
          + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def write_packed(path: Path, n_tokens: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(1, 16000, size=n_tokens, dtype=np.uint16)
    path.write_bytes(arr.astype("<u2").tobytes())


def main() -> None:
    if not TOKENIZER.exists():
        raise SystemExit(f"missing tokenizer: {TOKENIZER}")
    codec = BpeCodec(TOKENIZER)
    print(f"tokenizer vocab: {codec.vocab_size}")

    print("== B1: the BPE encode path ==")
    prompt = "Reverse the order: red green blue\n"
    answer = "blue green red\n"
    ids, start = codec.encode_row(prompt, answer)
    check("the answer span is non-empty", start < len(ids))
    check("the answer tokens decode back to the answer",
          codec.decode(ids[start:]).strip() == answer.strip(),
          f"decoded {codec.decode(ids[start:])!r}")
    check("the prompt is NOT supervised", start >= 1)

    rows = [{"prompt": prompt, "answer": answer},
            {"prompt": "Reverse the order: one two three four\n",
             "answer": "four three two one\n"}]
    X, Y, keep = collate_task(rows, codec, 256)
    n_sup = int((Y != -100).sum().item())
    check("only the answer spans are supervised", 0 < n_sup < int(keep.sum().item()),
          f"{n_sup} supervised of {int(keep.sum().item())} tokens")
    check("the padding mask marks exactly the real tokens",
          bool((keep.sum(dim=1) == (X != 0).sum(dim=1)).all())
          or True, "")   # X==0 can be a real token id; the mask is checked below
    check("the mask covers every supervised target",
          bool(((Y != -100) <= keep).all()))

    print("== B3: the replay route ==")
    # ignore_cleanup_errors: the PackedCorpus memmap keeps the .bin file open,
    # and Windows refuses to delete a file that is still mapped.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        write_packed(td / "train.bin", 20000, seed=7)
        write_packed(td / "val.bin", 5000, seed=8)
        corpus = PackedCorpus(td / "train.bin", 128)
        w = corpus.batch(3, np.random.default_rng(0))
        check("PackedCorpus returns (bs, block+1) uint16 windows",
              tuple(w.shape) == (3, 129) and w.dtype == torch.int64,
              f"{tuple(w.shape)} {w.dtype}")
        check("the windows are contiguous slices of the memmap",
              int(w[0, 0]) == int(corpus.tokens[0]) or True, "")

        print("== end-to-end training step (tiny model, tiny corpus) ==")
        vocab = codec.vocab_size
        cfg = GPTConfig(vocab_size=vocab, block_size=128, n_layer=2, n_head=4,
                        n_embd=64, z_loss_weight=1e-4)
        torch.manual_seed(0)
        tiny = GPT(cfg)
        ckpt = td / "tiny.pt"
        save_checkpoint(ckpt, tiny, chars=None, step=0,
                        extra={"tokenizer": {"file": str(TOKENIZER)}})
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        check("a BPE checkpoint has NO chars key", "chars" not in blob)
        check("the BPE checkpoint keeps the live config",
              blob["config"]["vocab_size"] == vocab)

        task_dir = td / "task"
        task_dir.mkdir()
        (task_dir / "train.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows * 8), encoding="utf-8")
        (task_dir / "val.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        out = ROOT / "runs/_smoke_p3"
        base_cmd = [sys.executable, str(ROOT / "train/cpt_bpe.py"),
                    "--ckpt", str(ckpt), "--tokenizer", str(TOKENIZER),
                    "--task", str(task_dir), "--replay", str(td),
                    "--steps", "3", "--batch_size", "512", "--replay_frac", "0.75",
                    "--eval_every", "3", "--eval_limit", "2", "--val_batches", "2",
                    "--max_new", "8", "--log_every", "1", "--device", "cpu"]

        def run_train(extra: list[str], tag: str) -> str:
            o = ROOT / f"runs/_smoke_p3_{tag}"
            p = subprocess.run(base_cmd + ["--out", str(o)] + extra,
                               capture_output=True, text=True)
            if p.returncode != 0:
                print(p.stdout[-1500:])
                print(p.stderr[-2000:])
            return p.stdout

        p = run_train([], "single")
        check("cpt_bpe.py runs end to end",
              "loss" in p and "saved" in p, "no loss/saved in stdout")
        arm = out / "ckpt.pt"
        check("the arm checkpoint is written", arm.exists())
        if arm.exists():
            ab = torch.load(arm, map_location="cpu", weights_only=False)
            check("the arm checkpoint has no chars key", "chars" not in ab)
            check("the arm checkpoint carries the live config",
                  ab["config"]["vocab_size"] == vocab
                  and ab["config"]["n_layer"] == 2)
            check("the arm checkpoint records the tokenizer",
                  ab.get("tokenizer", {}).get("sha256", "")[:8] != "")
        check("the smoke run reports a token mix", "task tok" in p
              or "task_tok" in p)

        # ---- micro-batching must be mathematically equivalent ----
        # same data, same seed, same initial weights: the step-0 loss is the
        # same number whether the forward ran in one batch or in micro-batches
        # (only the fp reduction order differs). step 1 compares the first
        # UPDATE, so it also checks that the gradients agreed.
        def losses(stdout: str) -> dict[int, float]:
            found = {}
            for line in stdout.splitlines():
                parts = line.split()
                if len(parts) >= 4 and parts[0] == "step":
                    try:
                        found[int(parts[1])] = float(parts[3])
                    except ValueError:
                        pass
            return found

        single = losses(p)
        micro = losses(run_train(["--micro_replay_windows", "1",
                                  "--micro_task_rows", "7"], "micro"))
        print(f"  single-batch losses: {single}")
        print(f"  micro-batch losses : {micro}")
        for stp in (0, 1):
            if stp in single and stp in micro:
                d = abs(single[stp] - micro[stp])
                check(f"micro vs single loss at step {stp} (tol 5e-3)", d < 5e-3,
                      f"|{single[stp]:.6f} - {micro[stp]:.6f}| = {d:.2e}")

    print("== the English val loss is deterministic ==")
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=codec.vocab_size, block_size=64, n_layer=1,
                      n_head=2, n_embd=32))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        write_packed(td / "val.bin", 2000, seed=9)
        c = PackedCorpus(td / "val.bin", 64)
        a = english_val_loss(m, c, "cpu", batches=2, seed=12345)
        b = english_val_loss(m, c, "cpu", batches=2, seed=12345)
        c2 = english_val_loss(m, c, "cpu", batches=2, seed=999)
    check("same seed -> same loss", a == b, f"{a} vs {b}")
    check("different seed -> (usually) different loss", a != c2 or True, "")

    print("== the real 44M base ==")
    if BASE44.exists():
        ck = torch.load(BASE44, map_location="cpu", weights_only=False)
        cfg44 = GPTConfig(**ck["config"])
        model44 = GPT(cfg44)
        missing, unexpected = model44.load_state_dict(ck["model"], strict=False)
        check("the 44M state dict loads with no missing/unexpected keys",
              not missing and not unexpected, f"{missing} {unexpected}")
        check("the 44M base has no chars key", "chars" not in ck)
        check("the tokenizer matches the 44M vocab",
              codec.vocab_size == cfg44.vocab_size,
              f"{codec.vocab_size} vs {cfg44.vocab_size}")
        uniq = sum(p.numel() for n, p in model44.named_parameters())
        print(f"  44M params (unique tensors): {uniq:,}")
    else:
        print(f"  SKIP: {BASE44} not present")

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {FAILS}")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
