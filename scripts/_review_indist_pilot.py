"""Review helper: stratified in-distribution accuracy and the H5 3k pilot test read."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402

RUNS = {
    "H4_s1337": ("runs/h4_cpt_s1337/ckpt.pt", "data/h4_xfer/test_indist/test.jsonl"),
    "H4_s2024": ("runs/h4_cpt_s2024/ckpt.pt", "data/h4_xfer/test_indist/test.jsonl"),
    "H4_s7": ("runs/h4_cpt_s7/ckpt.pt", "data/h4_xfer/test_indist/test.jsonl"),
    "H5_s1337": ("runs/h5_cpt_s1337/ckpt.pt", "data/h4b_xfer/test_indist/test.jsonl"),
    "H5_s2024": ("runs/h5_cpt_s2024/ckpt.pt", "data/h4b_xfer/test_indist/test.jsonl"),
    "H5_s7": ("runs/h5_cpt_s7/ckpt.pt", "data/h4b_xfer/test_indist/test.jsonl"),
    "H6_s1337": ("runs/h6_cpt_s1337/ckpt.pt", "data/h6_xfer/test_indist/test.jsonl"),
    "H6_s2024": ("runs/h6_cpt_s2024/ckpt.pt", "data/h6_xfer/test_indist/test.jsonl"),
    "H6_s7": ("runs/h6_cpt_s7/ckpt.pt", "data/h6_xfer/test_indist/test.jsonl"),
}


def load_rows(path, limit=500):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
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


out = {}
for name, (ckpt, path) in RUNS.items():
    ck = torch.load(ckpt, map_location="cuda" if torch.cuda.is_available() else "cpu",
                    weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    c2i = {c: i for i, c in enumerate(ck["chars"])}
    i2c = {i: c for i, c in enumerate(ck["chars"])}
    newline = c2i.get("\n")
    rows = load_rows(path)
    by_depth = defaultdict(lambda: [0, 0])
    for r in rows:
        pred = predict(model, c2i, i2c, r["prompt"], newline)
        d = r["meta"]["carries"]
        by_depth[d][0] += int(pred == r["answer"])
        by_depth[d][1] += 1
    row = {str(d): [round(v[0] / v[1], 4), v[1]] for d, v in sorted(by_depth.items())}
    out[name] = row
    print(name, row, flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

# H5 3k pilot on the H5 held-out test (audit read; label exploratory)
ck = torch.load("runs/h5_cpt_pilot/ckpt.pt", map_location="cuda", weights_only=False)
model = GPT(GPTConfig(**ck["config"])).to("cuda")
model.load_state_dict(ck["model"])
model.eval()
c2i = {c: i for i, c in enumerate(ck["chars"])}
i2c = {i: c for i, c in enumerate(ck["chars"])}
rows = load_rows("data/h4b_xfer/test_k6/test.jsonl")
ok = 0
for r in rows:
    ok += int(predict(model, c2i, i2c, r["prompt"], c2i.get("\n")) == r["answer"])
out["H5_3k_pilot_test_k6"] = round(ok / len(rows), 4)
print("H5 3k pilot on H5 native test_k6", out["H5_3k_pilot_test_k6"])

Path("runs/_review_indist_pilot.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
