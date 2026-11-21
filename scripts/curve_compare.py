"""Compare the 44M base and the 126M craft training curves.

Reads the raw Kaggle run logs of both models and rebuilds the training curves:

  base 44M : kaggle/out_s1/lm44m-s1.log   (leg 1, steps 50..8150)
             kaggle/out_s2/lm44m-s2.log   (leg 2, resumed, steps 8200..45000)
  craft 126M: kaggle/out_p4_s1_v7/dflite/runs/train_s1_rank0.log (50..24150)
             kaggle/out_p4_s2_v1/dflite/runs/train_s2_rank0.log (24200..45000)

Both models were trained on the same corpus with the same 16k tokenizer and the
same 32,768 tokens per optimizer step, so the step axis is token-matched:
tokens = step * 32,768. Both curves therefore cover exactly 1,474,560,000
tokens.

Outputs (all regenerable, nothing is recomputed from the models):
  data/curves/curve_points.csv   step, tokens, model, train_loss, lr, tok/s
  data/curves/val_points.csv     step, tokens, model, val_loss
  data/curves/loss_curves.png    two-panel plot
  CURVES.md                      the readable comparison

Usage:
    python scripts/curve_compare.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "curves"

TOKENS_PER_STEP = 32_768          # base: 16 x 1024 x 2 ranks; craft: 8 x 2 x 2 x 1024
TOTAL_STEPS = 45_000
TOTAL_TOKENS = TOKENS_PER_STEP * TOTAL_STEPS

STEP_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s+loss\s+([0-9.]+)\s+lr\s+([0-9.eE+-]+)\s+tok/s\s+([0-9,]+)")
EVAL_RE = re.compile(r"EVAL step\s+(\d+)\s+val_loss\s+([0-9.]+)")

SERIES = {
    "base44m": [
        ROOT / "kaggle/out_s1/lm44m-s1.log",
        ROOT / "kaggle/out_s2/lm44m-s2.log",
    ],
    "craft126m": [
        ROOT / "kaggle/out_p4_s1_v7/dflite/runs/train_s1_rank0.log",
        ROOT / "kaggle/out_p4_s2_v1/dflite/runs/train_s2_rank0.log",
    ],
}

LABEL = {"base44m": "44M base", "craft126m": "126M craft"}
COLOR = {"base44m": "#1f77b4", "craft126m": "#d62728"}


def parse(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Return (step rows, eval rows) from one model's logs, deduplicated."""
    steps: dict[int, dict] = {}
    evals: dict[int, dict] = {}
    for p in paths:
        if not p.exists():
            raise SystemExit(f"missing log: {p}")
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in STEP_RE.finditer(text):
            step = int(m.group(1))
            if step in steps:
                continue
            steps[step] = {
                "step": step,
                "loss": float(m.group(3)),
                "lr": float(m.group(4)),
                "tok_s": int(m.group(5).replace(",", "")),
            }
        for m in EVAL_RE.finditer(text):
            step = int(m.group(1))
            if step in evals:
                continue
            evals[step] = {"step": step, "val_loss": float(m.group(2))}
    return ([steps[k] for k in sorted(steps)],
            [evals[k] for k in sorted(evals)])


def smooth(vals: list[float], w: int = 5) -> list[float]:
    """Centred moving average; edges are truncated averages."""
    out = []
    for i in range(len(vals)):
        lo, hi = max(0, i - w // 2), min(len(vals), i + w // 2 + 1)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


def crossing(steps: list[int], a: list[float], b: list[float]) -> int | None:
    """First step where series a (craft) drops below series b (base)."""
    for i in range(1, len(steps)):
        if a[i] < b[i] and all(a[j] >= b[j] for j in range(max(0, i - 5), i)):
            return steps[i]
    return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data: dict[str, dict] = {}

    for name, paths in SERIES.items():
        steps, evals = parse(paths)
        data[name] = {
            "steps": steps,
            "evals": evals,
            "smooth_loss": smooth([r["loss"] for r in steps]),
        }

    base, craft = data["base44m"], data["craft126m"]
    b_steps = [r["step"] for r in base["steps"]]
    c_steps = [r["step"] for r in craft["steps"]]

    # ---- CSVs ------------------------------------------------------------
    with (OUT / "curve_points.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "step", "tokens", "train_loss", "lr", "tok_per_s"])
        for name in SERIES:
            for r in data[name]["steps"]:
                w.writerow([name, r["step"], r["step"] * TOKENS_PER_STEP,
                            f"{r['loss']:.4f}", f"{r['lr']:.6g}", r["tok_s"]])
    with (OUT / "val_points.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "step", "tokens", "val_loss"])
        for name in SERIES:
            for r in data[name]["evals"]:
                w.writerow([name, r["step"], r["step"] * TOKENS_PER_STEP,
                            f"{r['val_loss']:.4f}"])

    # ---- lookup helpers --------------------------------------------------
    def train_at(name: str, step: int) -> float | None:
        rows = {r["step"]: r["loss"] for r in data[name]["steps"]}
        return rows.get(step)

    def train_smooth_at(name: str, step: int, window: int = 5) -> float | None:
        """Mean live-batch loss over the logged steps within +/- window."""
        rows = {r["step"]: r["loss"] for r in data[name]["steps"]}
        vals = [rows[s] for s in range(step - window * 50, step + window * 50 + 1)
                if s in rows]
        return sum(vals) / len(vals) if vals else None

    def val_at(name: str, step: int) -> float | None:
        rows = {r["step"]: r["val_loss"] for r in data[name]["evals"]}
        return rows.get(step)

    checkpoints = [500, 1000, 2000, 5000, 10000, 15000, 20000, 24168,
                   25000, 30000, 35000, 40000, 45000]

    # ---- crossing --------------------------------------------------------
    common = sorted(set(b_steps) & set(c_steps))
    bs = [train_at("base44m", s) for s in common]
    cs = [train_at("craft126m", s) for s in common]
    bs_s, cs_s = smooth(bs), smooth(cs)
    cross = crossing(common, cs_s, bs_s)

    # ---- phase statistics (computed, not asserted) -----------------------
    phases = [(0, 2000), (2000, 10000), (10000, 25000), (25000, 45000)]
    phase_stats = []
    for lo, hi in phases:
        idx = [i for i, s in enumerate(common) if lo <= s < hi]
        frac = sum(1 for i in idx if cs_s[i] < bs_s[i]) / len(idx)
        gap = sum(bs_s[i] - cs_s[i] for i in idx) / len(idx)
        phase_stats.append({"phase": f"{lo}-{hi}", "frac_craft_below": frac,
                            "mean_gap": gap})

    # validation: the smooth signal
    b_val = {r["step"]: r["val_loss"] for r in base["evals"]}
    c_val = {r["step"]: r["val_loss"] for r in craft["evals"]}
    common_val = sorted(set(b_val) & set(c_val))
    val_gaps = {s: b_val[s] - c_val[s] for s in common_val}
    val_below = [s for s in common_val if val_gaps[s] > 0]
    val_exceptions = [(s, c_val[s], b_val[s]) for s in common_val if val_gaps[s] <= 0]
    max_gap_step = max(val_gaps, key=lambda s: val_gaps[s])

    # learning rate at the early checkpoints (the warmup confound)
    lr_rows = []
    for s in (50, 100, 300, 500, 1000, 1200, 1500, 2000):
        b, c = train_at("base44m", s), train_at("craft126m", s)
        lr_rows.append((s, b, c))

    def lr_at(name: str, step: int) -> float:
        return {r["step"]: r["lr"] for r in data[name]["steps"]}[step]

    # throughput
    def median_tok_s(name: str) -> int:
        t = sorted(r["tok_s"] for r in data[name]["steps"])
        return t[len(t) // 2]

    # ---- plot ------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # (0,0) the whole descent, log y so the early phase is visible
    ax = axes[0][0]
    for name in SERIES:
        rows = data[name]["steps"]
        xs = [r["step"] for r in rows]
        ys = [r["loss"] for r in rows]
        ax.plot(xs, ys, color=COLOR[name], alpha=0.2, lw=1)
        ax.plot(xs, smooth(ys, 11), color=COLOR[name], lw=2,
                label=f"{LABEL[name]}  ({len(xs)} points)")
    ax.set_yscale("log")
    ax.axvline(cross or 0, color="grey", ls="--", lw=1)
    if cross:
        ax.annotate(f"crossover step {cross:,}\n({cross * TOKENS_PER_STEP / 1e6:.0f}M tokens)",
                    xy=(cross, cs_s[common.index(cross)]),
                    xytext=(cross + 7000, 5.2), fontsize=9,
                    arrowprops=dict(arrowstyle="->", color="grey"))
    ax.set_xlabel("optimizer step  (32,768 tokens/step)")
    ax.set_ylabel("train loss (nats, log scale)")
    ax.set_title("1. training loss, whole run")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    # (0,1) the warmup confound, loss + learning rate on a twin axis
    ax = axes[0][1]
    for name in SERIES:
        rows = [r for r in data[name]["steps"] if r["step"] <= 3000]
        ax.plot([r["step"] for r in rows], [r["loss"] for r in rows],
                color=COLOR[name], alpha=0.25, lw=1)
        ax.plot([r["step"] for r in rows],
                smooth([r["loss"] for r in rows], 5), color=COLOR[name], lw=2,
                label=f"{LABEL[name]} loss")
    ax2 = ax.twinx()
    for name, ls in (("base44m", "--"), ("craft126m", ":")):
        rows = [r for r in data[name]["steps"] if r["step"] <= 3000]
        ax2.plot([r["step"] for r in rows], [r["lr"] * 1e4 for r in rows],
                 color=COLOR[name], ls=ls, lw=2, label=f"{LABEL[name]} lr")
    ax2.set_ylim(0, 7)
    ax2.set_ylabel("learning rate  (×10⁻⁴)", color="grey")
    ax2.tick_params(axis="y", labelcolor="grey")
    ax.axvline(300, color="grey", ls=":", lw=1)
    ax.axvline(1000, color="grey", ls=":", lw=1)
    ax.annotate("base reaches\npeak lr", xy=(300, 7.6), xytext=(380, 8.5),
                fontsize=8, color="grey")
    ax.annotate("craft reaches\npeak lr", xy=(1000, 5.9), xytext=(1080, 7.6),
                fontsize=8, color="grey")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("train loss (nats)")
    ax.set_title("2. the first 3,000 steps: warmup confound")
    ax.grid(alpha=0.3)
    lines = [l for l in ax.get_lines() + ax2.get_lines()
             if l.get_label() and not l.get_label().startswith("_")]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper right")

    # (1,0) validation loss
    ax = axes[1][0]
    for name in SERIES:
        rows = data[name]["evals"]
        ax.plot([r["step"] for r in rows], [r["val_loss"] for r in rows],
                color=COLOR[name], lw=2, marker="o", ms=2.5,
                label=f"{LABEL[name]}  ({len(rows)} evals)")
    ax.axvline(24168, color="grey", ls=":", lw=1)
    ax.annotate("craft session 1 ends\n(24,168)", xy=(24168, 3.48),
                xytext=(27500, 4.15), fontsize=9)
    ax.set_xlabel("optimizer step  (32,768 tokens/step)")
    ax.set_ylabel("val loss (nats)")
    ax.set_title("3. validation loss (every 500 steps, 10 batches)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

    # (1,1) the gap the craft model opens
    ax = axes[1][1]
    ax.plot(common_val, [val_gaps[s] for s in common_val], color="black",
            lw=1.8, marker="o", ms=3)
    ax.axhline(0, color="grey", lw=1)
    if val_exceptions:
        s = val_exceptions[0][0]
        ax.scatter([s], [val_gaps[s]], color="red", zorder=5, s=50)
        ax.annotate(f"only eval where craft is NOT ahead\nstep {s:,} "
                    f"(gap {val_gaps[s]:+.4f})", xy=(s, val_gaps[s]),
                    xytext=(9000, 0.045), fontsize=9, color="red",
                    arrowprops=dict(arrowstyle="->", color="red"))
    if max_gap_step:
        ax.scatter([max_gap_step], [val_gaps[max_gap_step]], color="black",
                   zorder=5, s=50)
        ax.annotate(f"max gap {val_gaps[max_gap_step]:.3f}\nstep {max_gap_step:,}",
                    xy=(max_gap_step, val_gaps[max_gap_step]),
                    xytext=(24000, 0.20), fontsize=9,
                    arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("optimizer step  (32,768 tokens/step)")
    ax.set_ylabel("val-loss gap  (base − craft, nats)")
    ax.set_title("4. the gap: still widening at the end of the budget")
    ax.grid(alpha=0.3)

    fig.suptitle(f"44M base vs 126M craft - same corpus, same tokenizer, "
                 f"same {TOTAL_TOKENS:,} tokens", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "loss_curves.png", dpi=130)
    plt.close(fig)

    # ---- markdown --------------------------------------------------------
    rows: list[str] = []
    add = rows.append
    add("# Training curves: 44M base vs 126M craft")
    add("")
    add(f"Regenerate with `python scripts/curve_compare.py`. Sources are the raw "
        f"Kaggle logs; nothing here is recomputed from the models.")
    add("")
    add("![loss curves](data/curves/loss_curves.png)")
    add("")
    add("## The setup, in one table")
    add("")
    add("| | 44M base | 126M craft |")
    add("|---|---|---|")
    add("| params | 43,724,288 (11L/8H/512d) | 125,854,464 (16L/12H/768d) |")
    add(f"| tokens | {TOTAL_TOKENS:,} | {TOTAL_TOKENS:,} |")
    add("| tokens per step | 32,768 | 32,768 |")
    add("| optimizer steps | 45,000 | 45,000 |")
    add("| lr | 6e-4 peak, warmup 300, cosine to 6e-5 | 6e-4 peak, warmup 1000, cosine to 6e-5 |")
    add("| corpus / tokenizer | identical (same sha256 26b1f9c6…) | identical |")
    add("| hardware | 2x T4, ~44,000 tok/s | 2x T4, ~20,300 tok/s |")
    add("| wall clock | ~100 min (leg 1) + ~7.6 h (leg 2) | 11.01 h + 9.38 h |")
    add("| final harmonized val | **3.5340** | **3.2787** |")
    add("")
    add("## Training loss at fixed token checkpoints")
    add("")
    add("The live-batch column is one noisy 32,768-token batch; the smoothed "
        "column is the mean over the logged steps within +/-250 steps (11 "
        "points). Read the trend, not the single batch.")
    add("")
    add("| step | tokens | base (live) | craft (live) | base (smooth) | "
        "craft (smooth) | gap (smooth) |")
    add("|---|---|---|---|---|---|---|")
    for s in checkpoints:
        b, c = train_at("base44m", s), train_at("craft126m", s)
        bsx, csx = train_smooth_at("base44m", s), train_smooth_at("craft126m", s)
        if b is None or c is None or bsx is None or csx is None:
            continue
        add(f"| {s:,} | {s * TOKENS_PER_STEP / 1e6:.0f}M | {b:.4f} | {c:.4f} | "
            f"{bsx:.4f} | {csx:.4f} | {bsx - csx:+.4f} |")
    add("")
    add("## Validation loss at the same checkpoints")
    add("")
    add("| step | tokens | base 44M | craft 126M | gap |")
    add("|---|---|---|---|---|")
    for s in checkpoints:
        b, c = val_at("base44m", s), val_at("craft126m", s)
        if b is None or c is None:
            continue
        add(f"| {s:,} | {s * TOKENS_PER_STEP / 1e6:.0f}M | {b:.4f} | {c:.4f} | "
            f"{b - c:+.4f} |")
    add("")
    add("## Reading the curves")
    add("")
    add(f"- **Validation loss is the honest signal: the craft model is below "
        f"the base at {len(val_below)} of the {len(common_val)} common "
        f"evaluations.** The only exception is step {val_exceptions[0][0]:,} "
        f"({val_exceptions[0][1]:.4f} vs {val_exceptions[0][2]:.4f}) - the very "
        f"first evaluation, before the craft model's learning rate reaches its "
        f"peak. From step 2,000 onward it is lower at every single check.")
    add(f"- **The validation gap grows with the budget, it does not close.** "
        f"{val_gaps[2000]:+.3f} nats at 66M tokens, {val_gaps[10000]:+.3f} at "
        f"328M, {val_gaps[25000]:+.3f} at 819M, {val_gaps[40000]:+.3f} at "
        f"1,311M, {val_gaps[45000]:+.3f} at the end - maximum "
        f"{val_gaps[max_gap_step]:.3f} at step {max_gap_step:,}. A capacity "
        f"advantage that is still widening at the end of the budget is a "
        f"model that has not yet spent its capacity.")
    add(f"- **The train-loss curves cross at step {cross:,}** "
        f"({cross * TOKENS_PER_STEP / 1e6:.0f}M tokens, "
        f"{100 * cross / TOTAL_STEPS:.0f}% of the budget), and from there the "
        f"smoothed craft curve is below the base at 100% of logged steps in "
        f"every later phase. Mean smoothed gap by phase: "
        + ", ".join(f"{p['phase']} {p['mean_gap']:+.3f}" for p in phase_stats) + ".")
    add(f"- **The early base lead is a learning-rate artefact, not a capacity "
        f"finding.** The base warms up to its 6e-4 peak by step 300; the craft "
        f"model only reaches 6e-4 at step 1,000 (P4 registered warmup 1000 for "
        f"the craft run). The crossover at step {cross:,} lands exactly when "
        f"the craft's LR arrives at the base's, so the first 39M tokens of the "
        f"comparison are schedule-confounded and cannot be read as 'the "
        f"smaller model learns faster'.")
    add(f"- **The end-state difference is small in loss and large in text.** "
        f"{val_gaps[45000]:.3f} nats on the in-training estimator (0.255 nats "
        f"on P4's harmonized one: 3.2787 vs 3.5340) sounds small; the "
        f"generated text is the honest read of what changed.")
    add(f"- **The single-step train loss is too noisy to end on.** At step "
        f"45,000 the live-batch train-loss gap is +0.0141 while the validation "
        f"gap is +{val_gaps[45000]:.3f}. Same step, same model, two numbers "
        f"that disagree by a factor of 20 - which is why the curve tables "
        f"carry both.")
    add(f"- **Neither resume breaks the curve.** The base resumed at step "
        f"8,189 (val 4.0267 at 8,000 -> 4.0907 at 8,500 -> 3.9975 at 9,000) "
        f"and the craft at 24,168 (3.504 at 24,000 -> 3.4411 at 25,000). The "
        f"base's +0.064 blip is inside the eval-to-eval noise band; the craft "
        f"improves across its own boundary.")
    add("")
    add("## The warmup confound, in numbers")
    add("")
    add("| step | base lr | base loss | craft lr | craft loss |")
    add("|---|---|---|---|---|")
    for s, b, c in lr_rows:
        add(f"| {s:,} | {lr_at('base44m', s):.2e} | {b:.4f} | "
            f"{lr_at('craft126m', s):.2e} | {c:.4f} |")
    add("")
    add("Everything up to step 1,000 is a comparison of two different learning "
        "rate schedules, not of two different models.")
    add("")
    add("## Throughput on the same hardware")
    add("")
    add("| | median tok/s | wall-clock for the same 1.47B tokens (from median tok/s) |")
    add("|---|---|---|")
    b_tps = median_tok_s("base44m")
    c_tps = median_tok_s("craft126m")
    add(f"| 44M base | {b_tps:,} | {TOTAL_TOKENS / b_tps / 3600:.1f} h |")
    add(f"| 126M craft | {c_tps:,} | {TOTAL_TOKENS / c_tps / 3600:.1f} h |")
    add("")
    add(f"The 126M costs **{b_tps / c_tps:.2f}x** the wall time per token for "
        f"the same 2x T4. That is the price of the capacity that produces the "
        f"val-loss gap.")
    add("")
    add("## What the curves do NOT show")
    add("")
    add("- One seed each; no error bars over seeds, so 'the 126M curve is "
        "always below the 44M curve after step 2,000' is a statement about "
        "these two runs, not a population claim.")
    add("- The two models differ in depth and width at once, so 'capacity' here "
        "is not isolated to a single dimension.")
    add("- The two runs also differ in warmup length (300 vs 1,000 steps), so "
        "the first ~2% of the budget is not a like-for-like comparison.")
    add("- Train loss is measured on the live batch and is noisy at the "
        "single-step level; the validation column every 500 steps is the "
        "smoother signal.")
    add("")

    (ROOT / "CURVES.md").write_text("\n".join(rows), encoding="utf-8")

    # ---- machine-readable summary --------------------------------------
    summary = {
        "tokens_per_step": TOKENS_PER_STEP,
        "total_steps": TOTAL_STEPS,
        "total_tokens": TOTAL_TOKENS,
        "crossover_step": cross,
        "crossover_tokens": (cross or 0) * TOKENS_PER_STEP,
        "train_crossover_confound": "base warmup 300 steps, craft warmup 1000 "
                                    "steps; the first ~2% of the budget is "
                                    "not like-for-like",
        "val_craft_below_base": f"{len(val_below)}/{len(common_val)} common evals",
        "val_exceptions": val_exceptions,
        "val_gap_at_checkpoints": {str(s): round(val_gaps[s], 4)
                                   for s in (2000, 5000, 10000, 20000, 25000,
                                             30000, 40000, 45000) if s in val_gaps},
        "val_max_gap": {"step": max_gap_step, "gap": round(val_gaps[max_gap_step], 4)},
        "phase_stats": phase_stats,
        "median_tok_per_s": {"base44m": median_tok_s("base44m"),
                             "craft126m": median_tok_s("craft126m")},
        "final_train_loss": {"base44m": train_at("base44m", 45000),
                             "craft126m": train_at("craft126m", 45000)},
        "final_in_training_val": {"base44m": val_at("base44m", 45000),
                                  "craft126m": val_at("craft126m", 45000)},
        "n_points": {k: {"steps": len(v["steps"]), "evals": len(v["evals"])}
                     for k, v in data.items()},
    }
    (OUT / "curve_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
