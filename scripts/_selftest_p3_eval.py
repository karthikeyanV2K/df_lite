"""Selftest for the Phase-3 evaluator (eval/p3_eval.py).

The Phase-3 read is ONE-SHOT, so the evaluator must be proven before it is
used on the real read set. This test never touches `data/p3_common`: it builds
a miniature read set (all 16 cells, 2 rows each) in a temporary directory and
scores a TINY random model on it, so the plumbing (cell discovery, BPE
encoding, the newline stop token, generation, the control cells' reversed
rate, the tokenizer sha256 check) is exercised without consuming the read.

Checks:
  1. all 16 cells are scored and the output JSON has the expected shape;
  2. the control cells carry a `reversed_rate`;
  3. a checkpoint whose recorded tokenizer sha256 does NOT match the file is
     REFUSED (a read can never silently use a different tokenizer);
  4. the real read set is untouched by this test.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "data"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from cpt_bpe import BpeCodec  # noqa: E402
from ckpt_utils import save_checkpoint  # noqa: E402
from gen_p3_reverse import FORMATS, CTRL_COPY, CTRL_SORT  # noqa: E402

FAILS: list[str] = []
TOKENIZER = ROOT / "kaggle/out_data/pretrain_data/tokenizer.json"


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}"
          + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def mini_read_set(out: Path, words: list[str]) -> None:
    """All 16 cells, 2 rows each."""
    for fmt in ("D", "ID"):
        for n in range(2, 9):
            cell = out / f"test_{fmt}_len{n}"
            cell.mkdir(parents=True, exist_ok=True)
            rows = []
            for i in range(2):
                ws = words[(i * n):(i * n) + n]
                rows.append({"prompt": FORMATS[fmt].format(words=" ".join(ws)),
                             "answer": " ".join(reversed(ws)) + "\n",
                             "meta": {"format": fmt, "length": n, "words": ws}})
            (cell / "test.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    for name, instruction in (("test_ctrl_copy", CTRL_COPY),
                               ("test_ctrl_sort", CTRL_SORT)):
        cell = out / name
        cell.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(2):
            ws = words[i * 3:(i * 3) + 3]
            rows.append({"prompt": instruction.format(words=" ".join(ws)),
                         "answer": " ".join(ws) + "\n",
                         "meta": {"format": name, "length": 3, "words": ws,
                                  "expected": " ".join(ws),
                                  "reversed": " ".join(reversed(ws))}})
        (cell / "test.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def main() -> None:
    if not TOKENIZER.exists():
        raise SystemExit(f"missing tokenizer: {TOKENIZER}")
    codec = BpeCodec(TOKENIZER)
    print(f"tokenizer vocab: {codec.vocab_size}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        words = ["apple", "bridge", "candle", "delta", "ember", "forest",
                 "garden", "harbor", "island", "jungle", "kernel", "lantern",
                 "meadow", "nectar", "orchid", "pepper", "quarry", "river",
                 "saddle", "timber", "umbrella", "valley", "willow", "zenith"]
        read = td / "mini"
        mini_read_set(read, words)

        cfg = GPTConfig(vocab_size=codec.vocab_size, block_size=128, n_layer=1,
                        n_head=2, n_embd=32)
        torch.manual_seed(0)
        tiny = GPT(cfg)
        ckpt = td / "tiny.pt"
        save_checkpoint(ckpt, tiny, chars=None, step=0,
                        extra={"tokenizer": {"file": str(TOKENIZER),
                                             "sha256": codec.sha256(),
                                             "vocab_size": codec.vocab_size}})
        out = td / "res.json"
        p = subprocess.run([sys.executable, str(ROOT / "eval/p3_eval.py"),
                            "--ckpts", f"tiny={ckpt}",
                            "--data", str(read),
                            "--tokenizer", str(TOKENIZER),
                            "--limit", "2", "--batch_size", "2",
                            "--out", str(out), "--device", "cpu"],
                           capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout[-3000:])
            print(p.stderr[-3000:])
        check("p3_eval.py runs on the miniature read set", p.returncode == 0,
              f"rc={p.returncode}")
        if out.exists():
            res = json.loads(out.read_text(encoding="utf-8"))
            cells = res["models"]["tiny"]["results"]
            check("all 16 cells are scored", len(cells) == 16, f"{len(cells)}")
            check("the control cells carry a reversed_rate",
                  "reversed_rate" in cells.get("test_ctrl_copy", {})
                  and "reversed_rate" in cells.get("test_ctrl_sort", {}))
            check("the meta records the tokenizer sha256",
                  res["meta"]["tokenizer_sha256"] == codec.sha256())
            check("the stop token is the newline id", res["meta"]["stop_id"] == 1,
                  f"stop_id={res['meta']['stop_id']}")

            # a checkpoint with the WRONG tokenizer hash must be refused
            bad = td / "bad.pt"
            save_checkpoint(bad, tiny, chars=None, step=0,
                            extra={"tokenizer": {"file": str(TOKENIZER),
                                                 "sha256": "0" * 64}})
            p2 = subprocess.run([sys.executable, str(ROOT / "eval/p3_eval.py"),
                                 "--ckpts", f"bad={bad}",
                                 "--data", str(read),
                                 "--tokenizer", str(TOKENIZER),
                                 "--limit", "2", "--batch_size", "2",
                                 "--device", "cpu"], capture_output=True, text=True)
            check("a tokenizer sha256 mismatch is refused",
                  p2.returncode != 0 and "sha256 mismatch" in (p2.stderr + p2.stdout),
                  f"rc={p2.returncode}")

    print("== the real read set is untouched ==")
    real = ROOT / "data/p3_common/meta.json"
    if real.exists():
        meta = json.loads(real.read_text(encoding="utf-8"))
        check("data/p3_common still audits PASS",
              meta.get("audit", {}).get("PASS") is True)
    else:
        check("data/p3_common exists", False, "missing")

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {FAILS}")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
