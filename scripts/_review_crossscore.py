"""Review helper: cross-score the three s1337 CPT checkpoints on the three
native test_k6 row samples plus a fresh common sample.

This is the cheapest version of the test-row-difficulty control: hold the model
fixed, vary the test rows.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402

DIGITS = "0123456789ABCDEF"


def load_rows(path: Path, offset: int = 0, limit: int = 500):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset:
                continue
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


@torch.no_grad()
def predict(model, c2i, i2c, prompt, newline, max_new=6):
    device = next(model.parameters()).device
    ids = [c2i[c] for c in prompt]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.cfg.block_size:])
        nxt = int(torch.argmax(logits[0, -1, :]))
        if nxt == newline:
            break
        out.append(i2c[nxt])
        idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        if idx.shape[1] >= model.cfg.block_size:
            break
    return "".join(out)


def eval_rows(model, chars, rows):
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i.get("\n")
    correct = []
    fmt = 0
    for r in rows:
        pred = predict(model, c2i, i2c, r["prompt"], newline)
        gold = r["answer"]
        correct.append(int(pred == gold))
        fmt += int(bool(pred) and all(c in DIGITS[: r["meta"]["base"]] for c in pred))
    n = len(rows)
    return {
        "n": n,
        "exact": round(sum(correct) / n, 4),
        "format_ok": round(fmt / n, 4),
        "correct": correct,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    ckpts = {
        "H4_s1337": "runs/h4_cpt_s1337/ckpt.pt",
        "H5_s1337": "runs/h5_cpt_s1337/ckpt.pt",
        "H6_s1337": "runs/h6_cpt_s1337/ckpt.pt",
    }
    files = {
        "H4rows": ("data/h4_xfer/test_k6/test.jsonl", 0),
        "H5rows": ("data/h4b_xfer/test_k6/test.jsonl", 0),
        "H6rows": ("data/h6_xfer/test_k6/test.jsonl", 0),
        "fresh": ("data/_review_common/test_k6/test.jsonl", 0),
    }
    blocks = {
        "H5rows_b2": ("data/h4b_xfer/test_k6/test.jsonl", 500),
        "H5rows_b3": ("data/h4b_xfer/test_k6/test.jsonl", 1000),
        "H5rows_b4": ("data/h4b_xfer/test_k6/test.jsonl", 1500),
    }
    out = {}
    for name, path in ckpts.items():
        ck = torch.load(path, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        chars = ck["chars"]
        jobs = dict(files)
        if name == "H5_s1337":
            jobs.update(blocks)
        out[name] = {}
        for fname, (fpath, offset) in jobs.items():
            t0 = time.time()
            rows = load_rows(Path(fpath), offset=offset, limit=500)
            res = eval_rows(model, chars, rows)
            out[name][fname] = res
            print(
                "%s on %-12s exact %.4f fmt %.4f  (%.1fs)"
                % (name, fname, res["exact"], res["format_ok"], time.time() - t0),
                flush=True,
            )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    Path("runs/_review_crossscore.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote runs/_review_crossscore.json")


if __name__ == "__main__":
    main()
