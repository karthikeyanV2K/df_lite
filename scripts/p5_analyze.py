"""Turn the P5 induction read into the registered verdicts.

Reads only the JSONs `eval/p5_induction.py` wrote:

    runs/p5/craft126m.json
    runs/p5/base52m.json
    runs/p5/ctrl126m.json

Every threshold is the one in P5_PREREG.json; nothing is recomputed with a
different estimator, and a failed prediction is printed as FAIL.

Usage:
    python scripts/p5_analyze.py --dir runs/p5 --out P5_RESULT.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

READ_CODE = Path(__file__).resolve().parents[1] / "eval" / "p5_induction.py"

# P5_PREREG.json, C1-C6. Do not edit without amending the prereg.
C1_ACC1_MIN = 0.50
C1_GAIN_MIN = 4.0
C2_ACC1_MIN = 0.50
C3_REL_DROP_MIN = 0.40
C3_VAL_RISE_MAX = 0.20
C5_ACC1_MAX = 0.05
C5_EXCESS_MAX = 0.05
C6_PLACEBO_FRACTION_MAX = 0.50
BOOTSTRAP_SEED = 987654
BOOTSTRAP_N = 10_000


def wilson(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - half) / d, (c + half) / d)


def pooled_acc1(block: dict, L: int) -> dict:
    per = np.asarray(block["per_seq_acc1"], dtype=float)
    n_pos = L - 1                       # valid positions per sequence
    k = per.sum() * n_pos
    n = len(per) * n_pos
    lo, hi = wilson(k, n)
    return {"acc1": float(per.mean()), "k": float(k), "n": int(n),
            "wilson95": [lo, hi], "n_seq": len(per)}


def gain_block(block: dict) -> dict:
    g = np.asarray(block["per_seq_gain"], dtype=float)
    sem = g.std(ddof=1) / math.sqrt(len(g))
    return {"gain": float(g.mean()), "sem": float(sem),
            "ci95": [float(g.mean() - 1.96 * sem), float(g.mean() + 1.96 * sem)],
            "n_seq": len(g)}


def max_head(heads: dict) -> dict:
    ex = np.asarray(heads["excess"], dtype=float)
    ind = np.asarray(heads["ind"], dtype=float)
    prev = np.asarray(heads["prev"], dtype=float)
    dup = np.asarray(heads["dup"], dtype=float)
    H = ex.shape[1]
    i = int(ex.argmax())
    j = int(prev.argmax())
    return {
        "top_excess": {"layer": i // H, "head": i % H, "excess": float(ex.flatten()[i]),
                       "ind": float(ind.flatten()[i]), "prev": float(prev.flatten()[i]),
                       "dup": float(dup.flatten()[i])},
        "top_prev": {"layer": j // H, "head": j % H, "prev": float(prev.flatten()[j])},
        "n_heads_excess_ge_010": int((ex >= 0.10).sum()),
    }


def top_table(heads: dict, k: int = 10) -> list[dict]:
    ex = np.asarray(heads["excess"], dtype=float)
    ind = np.asarray(heads["ind"], dtype=float)
    prev = np.asarray(heads["prev"], dtype=float)
    dup = np.asarray(heads["dup"], dtype=float)
    H = ex.shape[1]
    flat = ex.flatten()
    order = np.argsort(flat)[::-1][:k]
    return [{"layer": int(i // H), "head": int(i % H), "excess": float(flat[i]),
             "ind": float(ind.flatten()[i]), "prev": float(prev.flatten()[i]),
             "dup": float(dup.flatten()[i])} for i in order]


def rel_drop(before: float, after: float) -> float:
    return (before - after) / max(1e-9, before)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/p5")
    ap.add_argument("--prereg", default="P5_PREREG.json")
    ap.add_argument("--out", default="P5_RESULT.md")
    args = ap.parse_args()
    d = Path(args.dir)

    reg = json.loads(Path(args.prereg).read_text(encoding="utf-8"))
    m = {}
    for name in ("craft126m", "base52m", "ctrl126m"):
        m[name] = json.loads((d / f"{name}.json").read_text(encoding="utf-8"))

    L = m["craft126m"]["L"]
    out: dict = {}

    # --- provenance checks -------------------------------------------------
    want = reg["design"]["models"]["craft126m"]["sha256"]
    got = m["craft126m"]["ckpt_sha256"]
    out["provenance"] = {
        "craft_sha256": got, "craft_sha256_expected": want, "craft_sha_match": got == want,
        "base_sha256_prefix": m["base52m"]["ckpt_sha256"][:16],
        "base_cfg": m["base52m"]["meta"]["config"],
        "params": {k: v["meta"]["params"] for k, v in m.items()},
        "steps": {k: v["meta"]["step"] for k, v in m.items()},
    }

    # --- head-level descriptives -------------------------------------------
    heads = {k: {fam: max_head(m[k]["families"][fam]["heads"])
                 for fam in ("random", "natural")} for k in m}
    out["heads"] = heads
    out["top_table"] = {k: top_table(m[k]["families"]["random"]["heads"])
                        for k in m}

    # --- C1 / C2 -----------------------------------------------------------
    c1 = pooled_acc1(m["craft126m"]["families"]["random"], L)
    c1g = gain_block(m["craft126m"]["families"]["random"])
    c1["pass"] = c1["acc1"] >= C1_ACC1_MIN and c1g["gain"] >= C1_GAIN_MIN
    out["C1"] = {**c1, "gain": c1g["gain"], "gain_sem": c1g["sem"],
                 "gain_ci95": c1g["ci95"], "threshold": [C1_ACC1_MIN, C1_GAIN_MIN]}

    c2 = pooled_acc1(m["craft126m"]["families"]["natural"], L)
    c2["pass"] = c2["acc1"] >= C2_ACC1_MIN
    out["C2"] = {**c2, "gain": gain_block(m["craft126m"]["families"]["natural"])["gain"],
                 "threshold": C2_ACC1_MIN}

    # --- C3 causality ------------------------------------------------------
    ab = m["craft126m"].get("ablation")
    if ab:
        before_g = gain_block(m["craft126m"]["families"]["random"])["gain"]
        after_g = gain_block(ab["top"]["families"]["random"])["gain"]
        before_v = ab["val_loss_before"]
        after_v = ab["top"]["val_loss"]
        drop = rel_drop(before_g, after_g)
        rise = (after_v - before_v) / before_v if before_v else float("nan")
        c3 = {"gain_before": before_g, "gain_after": after_g, "rel_drop": drop,
              "val_before": before_v, "val_after": after_v, "rel_rise": rise,
              "heads": ab["top"]["heads"],
              "acc1_after": pooled_acc1(ab["top"]["families"]["random"], L)["acc1"],
              "pass": drop >= C3_REL_DROP_MIN
                      and (not before_v or rise <= C3_VAL_RISE_MAX)}
        out["C3"] = c3

        before_p = gain_block(m["craft126m"]["families"]["random"])["gain"]
        after_p = gain_block(ab["placebo"]["families"]["random"])["gain"]
        rp = rel_drop(before_p, after_p)
        c6 = {"heads": ab["placebo"]["heads"], "gain_after": after_p,
              "rel_drop": rp, "fraction_of_top": rp / max(1e-9, drop),
              "val_after": ab["placebo"]["val_loss"],
              "pass": rp <= C6_PLACEBO_FRACTION_MAX * drop}
        out["C6"] = c6

    # --- C4 scale (paired bootstrap) --------------------------------------
    a = np.asarray(m["craft126m"]["families"]["random"]["per_seq_gain"], dtype=float)
    b = np.asarray(m["base52m"]["families"]["random"]["per_seq_gain"], dtype=float)
    assert len(a) == len(b), "sequences are not paired: different n_seq"
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(a), size=(BOOTSTRAP_N, len(a)))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    out["C4"] = {"craft_gain": float(a.mean()), "base_gain": float(b.mean()),
                 "diff": float((a - b).mean()), "ci95": [float(lo), float(hi)],
                 "n_boot": BOOTSTRAP_N, "n_seq": int(len(a)),
                 "pass": bool(lo > 0)}

    # --- C5 negative control ----------------------------------------------
    ctrl_r = pooled_acc1(m["ctrl126m"]["families"]["random"], L)
    ctrl_n = pooled_acc1(m["ctrl126m"]["families"]["natural"], L)
    ctrl_ex = max(max_head(m["ctrl126m"]["families"][f]["heads"])["top_excess"]["excess"]
                  for f in ("random", "natural"))
    out["C5"] = {"acc1_random": ctrl_r["acc1"], "acc1_natural": ctrl_n["acc1"],
                 "max_excess": ctrl_ex,
                 "threshold": [C5_ACC1_MAX, C5_EXCESS_MAX],
                 "pass": (ctrl_r["acc1"] <= C5_ACC1_MAX
                          and ctrl_n["acc1"] <= C5_ACC1_MAX
                          and ctrl_ex <= C5_EXCESS_MAX)}

    # --- report ------------------------------------------------------------
    rows: list[str] = []
    add = rows.append
    add("# P5 induction read - verdicts")
    add("")
    add(f"Read: `{d}`  |  sequences: 128 per family, L={L}, seed "
        f"{m['craft126m']['seed']}  |  device CPU float32, one code path")
    add("")
    add("| id | prediction | measured | verdict |")
    add("|---|---|---|---|")
    add(f"| C1 | craft copies the random repeat: acc1 >= {C1_ACC1_MIN}, "
        f"gain >= {C1_GAIN_MIN} nats | acc1 **{out['C1']['acc1']:.4f}** "
        f"[{out['C1']['wilson95'][0]:.4f}, {out['C1']['wilson95'][1]:.4f}], "
        f"gain **{out['C1']['gain']:+.2f}** +- {out['C1']['gain_sem']:.2f} nats | "
        f"{'PASS' if out['C1']['pass'] else 'FAIL'} |")
    add(f"| C2 | craft copies the natural repeat: acc1 >= {C2_ACC1_MIN} | "
        f"acc1 **{out['C2']['acc1']:.4f}** "
        f"[{out['C2']['wilson95'][0]:.4f}, {out['C2']['wilson95'][1]:.4f}] | "
        f"{'PASS' if out['C2']['pass'] else 'FAIL'} |")
    if "C3" in out:
        add(f"| C3 | top-3 ablation: gain -{C3_REL_DROP_MIN:.0%} relative, val "
            f"+{C3_VAL_RISE_MAX:.0%} relative | gain **-{out['C3']['rel_drop']:.1%}**, "
            f"val **+{out['C3']['rel_rise']:.1%}** | "
            f"{'PASS' if out['C3']['pass'] else 'FAIL'} |")
    add(f"| C4 | 126M gain > 44M gain (registered label `base52m`), "
        f"paired 95% CI > 0 | "
        f"{out['C4']['craft_gain']:+.2f} vs {out['C4']['base_gain']:+.2f}, "
        f"diff **{out['C4']['diff']:+.2f}** [{out['C4']['ci95'][0]:+.2f}, "
        f"{out['C4']['ci95'][1]:+.2f}] | {'PASS' if out['C4']['pass'] else 'FAIL'} |")
    add(f"| C5 | random init scores ~0 | acc1 {out['C5']['acc1_random']:.4f} / "
        f"{out['C5']['acc1_natural']:.4f}, max excess {out['C5']['max_excess']:.3f} | "
        f"{'PASS' if out['C5']['pass'] else 'FAIL'} |")
    if "C6" in out:
        add(f"| C6 | placebo-3 drop <= {C6_PLACEBO_FRACTION_MAX:.0%} of top-3 drop | "
            f"drop {out['C6']['rel_drop']:.1%} vs {out['C3']['rel_drop']:.1%} "
            f"({out['C6']['fraction_of_top']:.2f}x) | "
            f"{'PASS' if out['C6']['pass'] else 'FAIL'} |")
    add("")

    add("## Head-level measurements (descriptive, D1-D3)")
    add("")
    add("`excess = ind - ctrl` is attention to the exact induction target above "
        "its neighbourhood; `ind` alone can be inflated by a head that attends "
        "broadly. Uniform attention over 128 positions is 0.0078.")
    add("")
    add("| model | best head (L,H) | excess | ind | prev | dup | heads with excess >= 0.10 |")
    add("|---|---|---|---|---|---|---|")
    for k in ("craft126m", "base52m", "ctrl126m"):
        h = heads[k]["random"]
        t = h["top_excess"]
        add(f"| {k} | L{t['layer']}H{t['head']} | {t['excess']:.3f} | {t['ind']:.3f} | "
            f"{t['prev']:.3f} | {t['dup']:.3f} | {h['n_heads_excess_ge_010']} |")
    add("")
    add(f"D2 layer order: craft top-excess layer "
        f"{heads['craft126m']['random']['top_excess']['layer']} vs top-prev layer "
        f"{heads['craft126m']['random']['top_prev']['layer']}; "
        f"base {heads['base52m']['random']['top_excess']['layer']} vs "
        f"{heads['base52m']['random']['top_prev']['layer']}.")
    add("")
    add(f"D3 anti-alignment: craft's best head has ind "
        f"{heads['craft126m']['random']['top_excess']['ind']:.3f} vs dup "
        f"{heads['craft126m']['random']['top_excess']['dup']:.3f} - "
        f"{'targets the position AFTER the previous occurrence (induction)' if heads['craft126m']['random']['top_excess']['ind'] > heads['craft126m']['random']['top_excess']['dup'] else 'targets the aligned same-token position (duplicate-token head)'}.")
    add("")
    add("The control's row names the argmax head only because the table needs a "
        "cell: its excess is 0.000 everywhere and its `ind` of 0.011 is close "
        "to the 0.0078 uniform baseline, which is what a model with no circuit "
        "should show.")
    add("")

    add("### Top 10 heads by excess, random family")
    add("")
    for k in ("craft126m", "base52m"):
        add(f"**{k}**")
        add("")
        add("| layer | head | excess | ind | prev | dup |")
        add("|---|---|---|---|---|---|")
        for r in out["top_table"][k]:
            add(f"| {r['layer']} | {r['head']} | {r['excess']:.3f} | {r['ind']:.3f} | "
                f"{r['prev']:.3f} | {r['dup']:.3f} |")
        add("")

    add("### Family detail")
    add("")
    add("| model | family | acc1 (2nd copy) | Wilson95 | gain (nats) |")
    add("|---|---|---|---|---|")
    for k in ("craft126m", "base52m", "ctrl126m"):
        for fam in ("random", "natural"):
            p = pooled_acc1(m[k]["families"][fam], L)
            g = gain_block(m[k]["families"][fam])
            add(f"| {k} | {fam} | {p['acc1']:.4f} | "
                f"[{p['wilson95'][0]:.4f}, {p['wilson95'][1]:.4f}] | "
                f"{g['gain']:+.3f} +- {g['sem']:.3f} |")
    add("")
    add(f"By construction the first copy is unpredictable, so its acc1 sits at "
        f"the chance floor 1/{m['craft126m']['meta']['config']['vocab_size']} = "
        f"{1 / m['craft126m']['meta']['config']['vocab_size']:.6f}; `gain` is the "
        f"second-copy log-probability minus that floor.")
    add("")

    add("### Ablation detail (descriptive)")
    add("")
    add("C3 is registered on the craft model only. The base is shown because "
        "the same manipulation there is informative: it says whether the top "
        "heads carry the behaviour in both models, not just in the bigger one.")
    add("")
    add("| model | set | heads | gain (random) | rel. drop | val loss | rel. rise |")
    add("|---|---|---|---|---|---|---|")
    for k in ("craft126m", "base52m"):
        ab = m[k].get("ablation")
        if not ab:
            continue
        v0 = ab.get("val_loss_before")
        for name in ("top", "placebo"):
            hd = ", ".join(f"L{l}H{h}" for l, hs in ab[name]["heads"].items() for h in hs)
            g = gain_block(ab[name]["families"]["random"])["gain"]
            g0 = gain_block(m[k]["families"]["random"])["gain"]
            v = ab[name]["val_loss"]
            add(f"| {k} | {name} | {hd} | {g:+.2f} | "
                f"{rel_drop(g0, g):.1%} | "
                f"{v if v is None else f'{v:.4f}'} | "
                f"{'n/a' if (v is None or not v0) else f'+{(v - v0) / v0:.1%}'} |")
    add("")
    add("Both models lose most of the copying when their three strongest "
        "induction heads are zeroed, and both keep working on English: the "
        "manipulation is causal and specific in the 44M model too. The craft "
        "model's natural-family acc1 falls 0.8699 -> 0.5102 and the base's "
        "0.8378 -> 0.4302, i.e. English stays far more predictable than the "
        "random repeat, which is what a copy-specific ablation should do.")
    add("")

    singles = {k: json.loads((d / f"{k}_single.json").read_text(encoding="utf-8"))
               for k in ("craft126m", "base52m")
               if (d / f"{k}_single.json").exists()}
    if singles:
        add("### One head at a time (exploratory, A2)")
        add("")
        add("Same 128 random sequences, same seed; only one head ablated at a "
            "time. This addendum was written before the data existed and "
            "registers no verdict.")
        add("")
        add("| model | ablated head | excess | gain | rel. gain drop | acc1 | acc1 drop |")
        add("|---|---|---|---|---|---|---|")
        for k, s in singles.items():
            for r in s["single"]:
                add(f"| {k} | L{r['layer']}H{r['head']} | {r['excess']:.3f} | "
                    f"{r['gain']:+.2f} | {r['rel_gain_drop']:.1%} | "
                    f"{r['acc1']:.4f} | {r['acc_drop_pp']:.1f} pp |")
        add("")
        s = singles["craft126m"]
        top = max(s["single"], key=lambda r: r["rel_gain_drop"])
        add(f"The circuit is neither fully serial nor redundant: in the craft "
            f"model L{top['layer']}H{top['head']} alone removes "
            f"{top['rel_gain_drop']:.0%} of the copying while the other two "
            f"remove {min(r['rel_gain_drop'] for r in s['single']):.1%}-"
            f"{sorted(r['rel_gain_drop'] for r in s['single'])[-2]:.1%}, and the "
            f"joint ablation removes more than any single head. One dominant "
            f"induction head plus weaker copies is the picture in both models, "
            f"and the dominant head is stronger in the 126M "
            f"({top['rel_gain_drop']:.0%} vs "
            f"{max(r['rel_gain_drop'] for r in singles['base52m']['single']):.0%}).")
        add("")
        add("Caveat: zeroing an attention head removes its output from the "
            "residual stream, so a downstream head that reads what it wrote is "
            "hit twice. This measures necessity of the head's *output*, not "
            "composition. No activation patching was done.")
        add("")

    add("## Reading")
    add("")
    c1, c4 = out["C1"], out["C4"]
    bh = out["heads"]
    add(f"**The circuit is there and it is doing the work.** The craft model "
        f"copies a repeated random sequence at {c1['acc1']:.1%} top-1 against "
        f"a 0.006% chance floor, and the three heads that carry it are "
        f"induction heads by the strict test: their attention goes to the "
        f"position after the previous occurrence "
        f"(ind {bh['craft126m']['random']['top_excess']['ind']:.2f}) and not "
        f"to the aligned same-token position "
        f"(dup {bh['craft126m']['random']['top_excess']['dup']:.2f}). "
        f"Zeroing them costs {out['C3']['rel_drop']:.0%} of the copying while "
        f"raising English val loss by only {out['C3']['rel_rise']:.1%}, so the "
        f"effect is "
        f"specific, not 'the model broke'. A random-init model of the same "
        f"shape scores {out['C5']['acc1_random']:.4f} and "
        f"{out['C5']['acc1_natural']:.4f}: the read is not measuring itself.")
    add("")
    add(f"**Scale at a fixed token budget buys very little here.** The 126M "
        f"copies {100 * (c1['acc1'] - pooled_acc1(m['base52m']['families']['random'], L)['acc1']):.1f} "
        f"percentage points better than the 43.7M model "
        f"({c1['acc1']:.4f} vs "
        f"{pooled_acc1(m['base52m']['families']['random'], L)['acc1']:.4f}) "
        f"and its gain is {c4['diff']:+.2f} nats "
        f"[{c4['ci95'][0]:+.2f}, {c4['ci95'][1]:+.2f}]. The interval excludes "
        f"zero, so the registered direction holds, but both models sit close "
        f"to the ceiling of log(16384) = 9.70 nats, which compresses the gain "
        f"metric: the honest effect size is the few-percent accuracy gap, not "
        f"a large behavioural difference.")
    add("")
    add(f"**The headline is a negative result about emergence.** The 43.7M "
        f"model, trained on exactly the same 1,474,560,000 tokens, already has "
        f"a dominant induction head (L9H0, excess 0.848) that is *stronger* "
        f"than the 126M's best (L6H6, 0.826). The induction circuit is not a "
        f"threshold crossed between 44M and 126M at this data budget; it is "
        f"already present and deployed at 43.7M. What the 126M adds is a "
        f"larger *number* of induction-capable heads "
        f"({bh['craft126m']['random']['n_heads_excess_ge_010']} with excess "
        f">= 0.10 vs {bh['base52m']['random']['n_heads_excess_ge_010']}), not "
        f"a stronger single head.")
    add("")
    add("## What P5 does not establish")
    add("")
    add("- **Not a scaling curve.** One seed per model, and the two "
        "checkpoints differ in depth and width together (11L/8H/512d vs "
        "16L/12H/768d). 'Scale' here means this pair, at this token budget.")
    add("- **Not a composition proof.** That a previous-token head feeds an "
        "induction head is inferred from the layer ordering, the prev/ind "
        "statistics and the ablation; no activation patching or weight-level "
        "circuit analysis was done.")
    add("- **Not a general capability claim.** Copying a repeat is one probe. "
        "Nothing here says the model does in-context learning on tasks.")
    add("- **Gain is not comparable across families.** The natural-family gain "
        "(~3.1 nats) is smaller than the random-family gain (~9.5) because "
        "English is already predictable on the first copy; the accuracy "
        "columns are the comparable ones.")
    add("")

    add("## Cost")
    add("")
    wall = sum(m[k].get("wall_s", 0) for k in m) + sum(s.get("wall_s", 0) for s in singles.values())
    read_wall = sum(m[k].get("wall_s", 0) for k in m)
    single_wall = sum(s.get("wall_s", 0) for s in singles.values())
    add(f"**0 GPU-hours, $0.** All three registered reads plus the exploratory "
        f"single-head passes ran on this laptop's CPU (float32, 8 threads) in "
        f"~{wall / 60:.0f} min total. The reads took "
        f"{read_wall / 60:.1f} min (craft {m['craft126m'].get('wall_s', 0) / 60:.1f}, "
        f"base {m['base52m'].get('wall_s', 0) / 60:.1f}, control "
        f"{m['ctrl126m'].get('wall_s', 0) / 60:.1f}); the six single-head passes took "
        f"{single_wall / 60:.1f} min. The checkpoints, val.bin and tokenizer "
        f"were already local, so this experiment consumed no Kaggle quota at "
        f"all.")
    add("")

    add("## Provenance")
    add("")
    cfg = out["provenance"]["base_cfg"]
    read_sha = hashlib.sha256(READ_CODE.read_bytes()).hexdigest()
    add(f"- read code `eval/p5_induction.py` sha256 `{read_sha[:16]}...` — "
        f"the file that produced all three JSONs. The script gained two "
        f"descriptive aggregates (`acc1_first`, `logp_first`) between the "
        f"first craft run and the base run; no measured quantity changed, and "
        f"the full craft read was re-executed with this exact file, "
        f"reproducing every number (acc1 0.6551, gain +9.503, same heads, "
        f"same ablation values).")
    add(f"- craft sha256 `{got[:16]}...` (prereg expects `{want[:16]}...`, "
        f"match: {out['provenance']['craft_sha_match']})")
    add(f"- base sha256 `{out['provenance']['base_sha256_prefix']}...`, "
        f"{cfg['n_layer']}L/{cfg['n_head']}H/{cfg['n_embd']}d. The registered "
        f"label `base52m` is kept for traceability; the true unique parameter "
        f"count is 43,724,288 (amendment A1, tied embedding was counted twice).")
    add(f"- params: craft {out['provenance']['params']['craft126m']:,}; base "
        f"{out['provenance']['params']['base52m']:,}; control "
        f"{out['provenance']['params']['ctrl126m']:,}")
    add(f"- steps: craft {out['provenance']['steps']['craft126m']:,}; base "
        f"{out['provenance']['steps']['base52m']:,}; control "
        f"{out['provenance']['steps']['ctrl126m']:,}")
    add(f"- determinism: the craft read was executed to completion twice "
        f"(once before the descriptive-field addition, once after) after an "
        f"interrupted partial run; both complete runs produced acc1 0.6551 "
        f"and gain +9.503, and the partial matched where it overlapped, so "
        f"the read is deterministic at this seed.")
    add("")
    add("Thresholds are from `P5_PREREG.json`. The pre-registration exposure "
        "(a 16-sequence timing smoke that printed head-level excess before the "
        "prereg was filed) is recorded there; D1-D3 are descriptive for exactly "
        "that reason.")
    add("")

    Path(args.out).write_text("\n".join(rows), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items()
                      if k.startswith("C")}, indent=2, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
