"""Base screening for every phase that resizes a checkpoint's vocabulary (B9).

The P1 failure mode was a gate on **base quality** (addition k=8 >= 0.95) rather
than on the **resize effect**. The six known addition bases score 0.8700-0.9967,
so the old bar sat inside the base distribution and voided 2 of 3 bases.

This tool applies the corrected rule:

    valid  <=>  post >= pre - 0.01  on the SAME rows
                AND '-' emission <= 0.5%

and reports the post-resize score as a **covariate** (`quality`), never as a
pass/fail bar. It reads `resize_report.json` files written by
`scripts/resize_vocab.py`; new reports carry `gate_pre` and `effect`, old ones
can be completed with `--measure` (which re-scores the pre-resize checkpoint,
no retraining).

Exit code: 0 when at least `--min_valid` bases pass, 2 otherwise, so an
orchestrator can stop BEFORE spending CPT hours on arms that cannot be analysed.

Usage:
  python scripts/screen_bases.py --reports "runs/observe1_s*_v20/resize_report.json"
  python scripts/screen_bases.py --reports "..." --measure   # fill in old reports
  python scripts/screen_bases.py --reports "runs/base_s*_v20/resize_report.json" --min_valid 2
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from model.gpt import GPT, GPTConfig  # noqa: E402
from resize_vocab import BASE19, gate, load_rows  # noqa: E402

DELTA_FLOOR = -0.01
DASH_CEIL = 0.005


def measure_pre(report: dict, gate_data: Path, limit: int, device: str) -> dict:
    """Score the pre-resize checkpoint on the same rows as the post gate."""
    src = ROOT / report["resize"]["source_ckpt"]
    ck = torch.load(src, map_location="cpu", weights_only=False)
    chars = list(ck["chars"])
    if chars != BASE19:
        raise SystemExit(f"{src}: expected the 19-char base vocabulary, got {chars!r}")
    cfg = {**dict(ck["config"]), "vocab_size": 19}
    model = GPT(GPTConfig(**cfg)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    rows = [r for r in load_rows(gate_data / "test_k8" / "test.jsonl")
            if r["meta"]["carries"] >= 3][:limit]
    return gate(model, chars, rows, device)


def classify(rep: dict, gate_data: Path, limit: int, device: str,
             do_measure: bool) -> dict:
    post = rep["gate"]
    pre = rep.get("gate_pre")
    if pre is None and "effect" in rep:
        pre_score = rep["effect"]["pre_addition_k8_exact"]
        delta = rep["effect"]["delta"]
    else:
        if pre is None:
            if not do_measure:
                return {
                    "status": "unmeasured",
                    "valid": False,
                    "reason": ("no pre-resize measurement in the report; "
                               "re-run with --measure"),
                    "post_addition_k8_exact": post["addition_k8_exact"],
                    "quality": post["addition_k8_exact"],
                }
            print(f"  measuring pre-resize checkpoint for {rep['resize']['source_ckpt']} ...",
                  flush=True)
            pre = measure_pre(rep, gate_data, limit, device)
        pre_score = pre["addition_k8_exact"]
        delta = round(post["addition_k8_exact"] - pre_score, 4)

    dash_ok = (post["dash_in_prediction_rate"] <= DASH_CEIL
               and post["dash_argmax_rate"] <= DASH_CEIL)
    valid = bool(delta >= DELTA_FLOOR and dash_ok)
    reasons = []
    if delta < DELTA_FLOOR:
        reasons.append(f"resize cost {delta:+.4f} (< {DELTA_FLOOR:+.2f})")
    if not dash_ok:
        reasons.append("'-' emitted above 0.5%")
    return {
        "status": "valid" if valid else "VOID",
        "valid": valid,
        "pre_addition_k8_exact": pre_score,
        "post_addition_k8_exact": post["addition_k8_exact"],
        "delta": delta,
        "dash_in_prediction_rate": post["dash_in_prediction_rate"],
        "dash_argmax_rate": post["dash_argmax_rate"],
        "quality": post["addition_k8_exact"],
        "legacy_absolute_gate_pass": bool(post.get("gate_pass")),
        "reasons": reasons,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="runs/observe1_s*_v20/resize_report.json",
                    help="glob for resize_report.json files")
    ap.add_argument("--gate_data", default="data/observe1_xfer")
    ap.add_argument("--gate_limit", type=int, default=500)
    ap.add_argument("--min_valid", type=int, default=2)
    ap.add_argument("--measure", action="store_true",
                    help="re-score the pre-resize checkpoint when the report lacks it")
    ap.add_argument("--out", default="runs/base_screen.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    gate_data = ROOT / args.gate_data

    paths = sorted(glob.glob(str(ROOT / args.reports)))
    if not paths:
        raise SystemExit(f"no reports matched {args.reports!r}")

    out: dict = {}
    for path in paths:
        p = Path(path)
        rep = json.loads(p.read_text(encoding="utf-8"))
        seed = str(rep["resize"].get("seed", p.parent.name))
        res = classify(rep, gate_data, args.gate_limit, device, args.measure)
        res["report"] = str(p.relative_to(ROOT))
        res["source_ckpt"] = rep["resize"].get("source_ckpt")
        out[seed] = res
        print(f"{seed:>10}  pre {res.get('pre_addition_k8_exact', float('nan')):.4f}"
              f"  post {res['post_addition_k8_exact']:.4f}"
              f"  delta {res.get('delta', float('nan')):+.4f}"
              f"  quality {res['quality']:.4f}"
              f"  -> {res['status']}"
              + (f"  ({'; '.join(res['reasons'])})" if res.get("reasons") else ""))

    valid = [s for s, v in out.items() if v["valid"]]
    void = [s for s, v in out.items() if not v["valid"]]
    summary = {
        "rule": "post >= pre - 0.01 on the same rows, '-' emission <= 0.5%",
        "delta_floor": DELTA_FLOOR,
        "dash_ceiling": DASH_CEIL,
        "min_valid": args.min_valid,
        "n_reports": len(out),
        "valid": valid,
        "void": void,
        "enough": len(valid) >= args.min_valid,
        "bases": out,
    }
    outp = ROOT / args.out
    outp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nvalid={valid}  void={void}  ->  wrote {outp}")
    if not summary["enough"]:
        print(f"*** fewer than {args.min_valid} valid bases: do NOT start CPT arms ***")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
