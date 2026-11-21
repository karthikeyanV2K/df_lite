"""Review helper: the full 3x3 ladder re-scored on (a) each run's native first-500
test rows and (b) one common fresh 500-row test set.

Writes per-row predictions so paired and feature analyses are possible.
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
RUNS = {
    ("H4", "s1337"): "runs/h4_cpt_s1337/ckpt.pt",
    ("H4", "s2024"): "runs/h4_cpt_s2024/ckpt.pt",
    ("H4", "s7"): "runs/h4_cpt_s7/ckpt.pt",
    ("H5", "s1337"): "runs/h5_cpt_s1337/ckpt.pt",
    ("H5", "s2024"): "runs/h5_cpt_s2024/ckpt.pt",
    ("H5", "s7"): "runs/h5_cpt_s7/ckpt.pt",
    ("H6", "s1337"): "runs/h6_cpt_s1337/ckpt.pt",
    ("H6", "s2024"): "runs/h6_cpt_s2024/ckpt.pt",
    ("H6", "s7"): "runs/h6_cpt_s7/ckpt.pt",
}
NATIVE = {
    "H4": "data/h4_xfer/test_k6/test.jsonl",
    "H5": "data/h4b_xfer/test_k6/test.jsonl",
    "H6": "data/h6_xfer/test_k6/test.jsonl",
}
COMMON = "data/_review_common/test_k6/test.jsonl"


def load_rows(path, offset=0, limit=500):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset or not line.strip():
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
    correct, preds = [], []
    for r in rows:
        pred = predict(model, c2i, i2c, r["prompt"], newline)
        preds.append(pred)
        correct.append(int(pred == r["answer"]))
    n = len(rows)
    return {"n": n, "exact": round(sum(correct) / n, 4), "correct": correct, "pred": preds}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    native_rows = {e: load_rows(p) for e, p in NATIVE.items()}
    common_rows = load_rows(COMMON)
    out = {}
    for (exp, seed), path in RUNS.items():
        ck = torch.load(path, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        t0 = time.time()
        nat = eval_rows(model, ck["chars"], native_rows[exp])
        com = eval_rows(model, ck["chars"], common_rows)
        out["%s_%s" % (exp, seed)] = {"native": nat, "common": com}
        print(
            "%s %-5s native %.4f  common %.4f  (%.0fs)"
            % (exp, seed, nat["exact"], com["exact"], time.time() - t0),
            flush=True,
        )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    Path("runs/_review_ladder_common.json").write_text(json.dumps(out), encoding="utf-8")
    print("wrote runs/_review_ladder_common.json")


if __name__ == "__main__":
    main()
