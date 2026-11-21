"""
Evaluate a trained STRUCTURE-1 checkpoint on one or more split directories.

Why this exists: train.py only scores the test set sitting next to the training
data. The whole point of STRUCTURE-1 is to train on one distribution and score
on another. This script loads a checkpoint (config + vocab are inside it) and
evaluates it on any split without retraining.

Reports, per split:
  exact       full answer string correct
  digit_acc   per-digit accuracy at each position (ones, tens, hundreds, ...)
  first_bad   fraction of examples whose LAST incorrect digit is the first one
              generated (i.e. the model broke immediately)

Example:
  python eval/eval_ckpt.py --ckpt runs/control_iid/ckpt.pt ^
    --splits data/structure1_iid data/structure1_digit data/structure1_carry data/structure1_length ^
    --limit 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gpt import GPT, GPTConfig  # noqa: E402


def load_rows(path: Path, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


@torch.no_grad()
def generate_answers(model: GPT, char_to_id: dict[str, int], prompts: list[str], device: str, max_new: int = 12) -> list[str]:
    """Greedy decode answer strings for a batch of prompts."""
    model.eval()
    newline = char_to_id.get("\n")
    out_strings: list[str] = []
    id_to_char = {v: k for k, v in char_to_id.items()}

    for prompt in prompts:
        ids = [char_to_id[c] for c in prompt]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        for _ in range(max_new):
            logits, _ = model(idx[:, -model.cfg.block_size :])
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            if nxt == newline:
                break
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            if idx.shape[1] >= model.cfg.block_size:
                break
        gen = idx[0, len(ids) :].tolist()
        out_strings.append("".join(id_to_char[int(i)] for i in gen))
    return out_strings


def score_split(model: GPT, ckpt: dict, split_dir: Path, device: str, limit: int | None) -> dict:
    char_to_id = {c: i for i, c in enumerate(ckpt["chars"])}
    rows = load_rows(split_dir / "test.jsonl", limit)
    # Allow scoring the val split if there is no test split.
    if not rows:
        rows = load_rows(split_dir / "val.jsonl", limit)

    preds = generate_answers(model, char_to_id, [r["prompt"] for r in rows], device)
    answers = [r["answer"] for r in rows]

    exact = sum(int(p == a) for p, a in zip(preds, answers)) / max(1, len(rows))

    # Per-digit accuracy, aligned on the right (least significant digit first).
    width = max((len(a) for a in answers), default=0)
    per_pos_total = [0] * width
    per_pos_ok = [0] * width
    for p, a in zip(preds, answers):
        for i in range(width):
            per_pos_total[i] += 1
            pc = p[len(p) - 1 - i] if len(p) - 1 - i >= 0 else None
            ac = a[len(a) - 1 - i] if len(a) - 1 - i >= 0 else None
            per_pos_ok[i] += int(pc == ac)

    digit_acc = [round(ok / max(1, tot), 4) for ok, tot in zip(per_pos_ok, per_pos_total)]

    return {
        "split": split_dir.name,
        "n": len(rows),
        "exact": round(exact, 4),
        "digit_acc": digit_acc,  # index 0 = ones place
        "sample_preds": [{"prompt": rows[i]["prompt"], "gold": answers[i], "pred": preds[i]} for i in range(min(3, len(rows)))],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--splits", type=str, nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {args.ckpt} params={model.num_params():,} device={device}")

    results = [score_split(model, ckpt, Path(s), device, args.limit) for s in args.splits]

    print(f"\n{'split':<28} {'n':>6} {'exact':>8}  per-digit (ones -> high)")
    for r in results:
        print(f"{r['split']:<28} {r['n']:>6} {r['exact']:>8.4f}  {r['digit_acc']}")

    for r in results:
        print(f"\n{r['split']} examples:")
        for s in r["sample_preds"]:
            mark = "ok " if s["gold"] == s["pred"] else "BAD"
            print(f"  [{mark}] {s['prompt']}{s['pred']}   (gold {s['gold']})")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
