"""
Resize a 19-character checkpoint's vocabulary to 20 by APPENDING one character.

The subtraction family needs a '-' token that the OBSERVE-1 addition bases have
never seen. The 19 characters are

    ['\\n', '+', '0'..'9', '=', 'A'..'F']

which are stored in SORTED order. '-' is ASCII 45, so a re-sort would put it at
index 2 and remap every existing token id -- that would invalidate every
checkpoint in the project. Therefore this utility APPENDS '-' at id 19 and
leaves ids 0..18 untouched.

What it does:
  1. loads the checkpoint and asserts the 19-character vocabulary and the shape
     of every vocabulary-indexed tensor;
  2. asserts that tok_emb.weight and lm_head.weight are the SAME tensor (the
     embeddings are tied), because the append must keep them tied;
  3. appends one row drawn from N(0, sigma) where sigma is the per-element
     standard deviation of the EXISTING trained embedding matrix, using a
     seeded generator so the resize is reproducible;
  4. sets config.vocab_size = 20 and chars = chars + ['-'];
  5. re-loads the result into a fresh GPT and runs a forward pass;
  6. optionally runs the post-resize manipulation gate: the old 2-operand
     addition skill (OBSERVE-1 test_k8, carries >= 3) must still be >= 0.95
     exact, and the new '-' must not be emitted above 0.5% of the time.

Usage:
  python scripts/resize_vocab.py `
      --ckpt runs/observe1_s911/ckpt.pt `
      --out  runs/observe1_s911_v20/ckpt.pt `
      --seed 911 --gate_data data/observe1_xfer
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.gpt import GPT, GPTConfig  # noqa: E402

BASE19 = ["\n", "+", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
          "=", "A", "B", "C", "D", "E", "F"]


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@torch.no_grad()
def gate(model: GPT, chars: list[str], rows: list[dict], device: str,
         max_new: int = 8) -> dict:
    """The old addition skill must survive, and '-' must stay silent."""
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    newline = c2i.get("\n")
    dash_id = c2i.get("-")

    correct = 0
    dash_in_pred = 0
    dash_argmax = 0
    dash_probs: list[float] = []
    preds: list[str] = []

    for r in rows:
        ids = [c2i[c] for c in r["prompt"]]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out: list[str] = []
        first_logit = None
        for step in range(max_new):
            logits, _ = model(idx[:, -model.cfg.block_size:])
            last = logits[0, -1, :].float()
            if step == 0:
                first_logit = last
            nxt = int(torch.argmax(last).item())
            if nxt == newline:
                break
            out.append(i2c[nxt])
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            if idx.shape[1] >= model.cfg.block_size:
                break
        pred = "".join(out)
        preds.append(pred)
        correct += int(pred == r["answer"])
        dash_in_pred += int("-" in pred)
        if dash_id is not None and first_logit is not None:
            probs = torch.softmax(first_logit, dim=-1)
            dash_argmax += int(int(torch.argmax(first_logit).item()) == dash_id)
            dash_probs.append(float(probs[dash_id].item()))

    n = max(1, len(rows))
    return {
        "n": len(rows),
        "addition_k8_exact": round(correct / n, 4),
        "dash_in_prediction_rate": round(dash_in_pred / n, 6),
        "dash_argmax_rate": round(dash_argmax / n, 6),
        "dash_mean_prob_first_token": round(sum(dash_probs) / max(1, len(dash_probs)), 8),
        "sample_preds": preds[:5],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--new_char", default="-")
    ap.add_argument("--seed", type=int, required=True,
                    help="seed for the new embedding row (use the base checkpoint's seed)")
    ap.add_argument("--expect_vocab", type=int, default=19)
    ap.add_argument("--gate_data", default=None,
                    help="OBSERVE-1 data dir; enables the post-resize gate")
    ap.add_argument("--gate_limit", type=int, default=500)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ck["config"])
    chars = list(ck["chars"])
    sd = ck["model"]

    # --- 1. the vocabulary is what we think it is -----------------------------
    if cfg_dict["vocab_size"] != args.expect_vocab:
        raise SystemExit(f"expected vocab_size {args.expect_vocab}, got {cfg_dict['vocab_size']}")
    if chars != BASE19:
        raise SystemExit(f"unexpected character list: {chars!r}")
    if args.new_char in chars:
        raise SystemExit(f"{args.new_char!r} is already in the vocabulary")

    # --- 2. the embeddings are tied and both keys are present ------------------
    for key in ("tok_emb.weight", "lm_head.weight"):
        if key not in sd:
            raise SystemExit(f"state dict is missing {key}")
        if tuple(sd[key].shape) != (args.expect_vocab, cfg_dict["n_embd"]):
            raise SystemExit(f"{key} has shape {tuple(sd[key].shape)}, expected "
                             f"({args.expect_vocab}, {cfg_dict['n_embd']})")
    if sd["tok_emb.weight"].data_ptr() != sd["lm_head.weight"].data_ptr():
        raise SystemExit("tok_emb.weight and lm_head.weight are NOT tied; refusing to resize")

    emb = sd["tok_emb.weight"]
    sigma = float(emb.std().item())
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    new_row = torch.randn(cfg_dict["n_embd"], generator=g, dtype=torch.float32) * sigma

    new_emb = torch.cat([emb, new_row.unsqueeze(0)], dim=0).contiguous()
    sd["tok_emb.weight"] = new_emb
    sd["lm_head.weight"] = new_emb.clone()   # same values, independent storage

    cfg_dict["vocab_size"] = args.expect_vocab + 1
    new_chars = chars + [args.new_char]

    out = {
        "model": sd,
        "config": cfg_dict,
        "chars": new_chars,
        "step": ck.get("step"),
        "metrics": ck.get("metrics"),
        "test_loss": ck.get("test_loss"),
        "test_exact": ck.get("test_exact"),
        "resize": {
            "from_vocab": args.expect_vocab,
            "to_vocab": cfg_dict["vocab_size"],
            "new_char": args.new_char,
            "new_char_id": args.expect_vocab,
            "appended": True,
            "re_sorted": False,
            "seed": args.seed,
            "sigma": sigma,
            "source_ckpt": str(args.ckpt),
            "source_step": ck.get("step"),
        },
    }

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, outp)
    print(f"resized {args.ckpt} -> {outp}")
    print(f"  vocab {args.expect_vocab} -> {cfg_dict['vocab_size']}, "
          f"new char {args.new_char!r} at id {args.expect_vocab} (appended, not re-sorted)")
    print(f"  sigma (per-element std of the trained embedding matrix) = {sigma:.6f}")

    # --- 3. the resized checkpoint loads and runs ------------------------------
    model = GPT(GPTConfig(**cfg_dict)).to(device)
    model.load_state_dict(out["model"])
    model.eval()
    if model.lm_head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise SystemExit("the reloaded model is not tied")
    with torch.no_grad():
        probe = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=device)
        logits, _ = model(probe)
    print(f"  forward pass OK, logits {tuple(logits.shape)}, "
          f"params {model.num_params():,}")

    report = {"resize": out["resize"], "forward_ok": True}

    # --- 4. the manipulation gate ----------------------------------------------
    # Two readings, deliberately kept separate:
    #   * `gate`       -- the legacy absolute bar (addition k=8 >= 0.95). It is
    #                     mis-calibrated: the six known bases span 0.8700-0.9967,
    #                     so the bar sits inside the base distribution (P1_RESULT
    #                     §5, AUDIT.md §9). Kept so old reports stay comparable.
    #   * `effect`     -- the corrected gate: score the SAME rows on the
    #                     PRE-resize checkpoint and require post >= pre - 0.01.
    #                     This measures the resize, not base quality; the
    #                     post-score is reported as a covariate.
    if args.gate_data:
        rows = load_rows(Path(args.gate_data) / "test_k8" / "test.jsonl")
        rows = [r for r in rows if r["meta"]["carries"] >= 3][: args.gate_limit]

        pre_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        pre_model = GPT(GPTConfig(**{**cfg_dict, "vocab_size": args.expect_vocab})).to(device)
        pre_model.load_state_dict(pre_ck["model"])
        pre_model.eval()
        pre_res = gate(pre_model, chars, rows, device)

        g_res = gate(model, new_chars, rows, device)
        g_res["gate_pass"] = bool(g_res["addition_k8_exact"] >= 0.95
                                  and g_res["dash_in_prediction_rate"] <= 0.005
                                  and g_res["dash_argmax_rate"] <= 0.005)
        report["gate"] = g_res
        report["gate_pre"] = pre_res

        delta = g_res["addition_k8_exact"] - pre_res["addition_k8_exact"]
        effect_pass = bool(delta >= -0.01
                           and g_res["dash_in_prediction_rate"] <= 0.005
                           and g_res["dash_argmax_rate"] <= 0.005)
        report["effect"] = {
            "pre_addition_k8_exact": pre_res["addition_k8_exact"],
            "post_addition_k8_exact": g_res["addition_k8_exact"],
            "delta": round(delta, 4),
            "threshold": -0.01,
            "gate_pass": effect_pass,
            "post_quality_covariate": g_res["addition_k8_exact"],
            "note": ("the corrected gate (P1_RESULT.md §7): it bounds the damage "
                     "the resize itself did, and reports the base's own quality "
                     "as a covariate instead of gating on it"),
        }

        print("\nmanipulation gate (addition k=8, carries>=3, same 500 rows):")
        print(f"  pre-resize exact         {pre_res['addition_k8_exact']:.4f}")
        print(f"  post-resize exact        {g_res['addition_k8_exact']:.4f}"
              f"   (delta {delta:+.4f})")
        print(f"  dash_in_prediction_rate  {g_res['dash_in_prediction_rate']:.4%}   (gate <= 0.5%)")
        print(f"  dash_argmax_rate        {g_res['dash_argmax_rate']:.4%}   (gate <= 0.5%)")
        print(f"  dash_mean_prob          {g_res['dash_mean_prob_first_token']:.3e}")
        print(f"  LEGACY absolute gate (k8 >= 0.95): "
              f"{'PASS' if g_res['gate_pass'] else 'FAIL'}")
        print(f"  EFFECT gate (post >= pre - 0.01):  "
              f"{'PASS' if effect_pass else 'FAIL'}")

    rep = outp.parent / "resize_report.json"
    rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {rep}")

    if args.gate_data and not report["gate"]["gate_pass"]:
        raise SystemExit("POST-RESIZE GATE FAILED - this base is void")


if __name__ == "__main__":
    main()
