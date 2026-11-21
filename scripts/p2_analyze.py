"""Phase-2 analysis: the 5 registered predictions, M0-M5, paired tests (P2_PREREG.json).

Reads the ONE-SHOT read (`runs/p2_eval/*.json` and the per-row vectors in
`runs/p2_eval/*.rows.json`), the base competence screens
(`runs/p2_base_status.json`, `runs/p2_screen/*.json`) and the read-set audit
(`data/p2_common/meta.json`), and produces:

  - the per-seed table (base k8 covariate, d2/d1/d0, the three controls,
    indist, retention) with Wilson 95% CIs;
  - the 5 registered predictions as PASS / FAIL / n/a, judged ONLY by the
    registered thresholds and scopes;
  - the paired McNemar exact tests (d1 vs d2, d0 vs d1, each arm vs its base)
    on the same rows;
  - the family mean and SD over the VALID bases only (never instead of the
    per-seed values).

It computes nothing that was not registered, and it never re-reads a model.

    python scripts/p2_analyze.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [31415, 27182, 16180]
CELLS = ([f"k{k}" for k in range(7)]
         + ["k6_wrong", "k6_capped", "k6_zeros", "indist", "retention"])
MIN_VALID = 2
BASE_K8_MIN = 0.92

# registered thresholds (P2_PREREG.json)
T_D1 = 0.80
T_D0 = 0.90
T_CTRL_DELTA = 0.10
T_ZEROS = 0.30
T_RETENTION = 0.95
T_PRE_K6 = 0.0


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = (z / d) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(a: list[int], b: list[int]) -> tuple[int, int, float]:
    """Exact two-sided McNemar on paired binary vectors.

    Returns (b01, b10, p). b01 = rows where a is right and b is wrong;
    b10 = rows where a is wrong and b is right.
    """
    if len(a) != len(b):
        raise ValueError(f"paired vectors differ in length: {len(a)} vs {len(b)}")
    b01 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    b10 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = b01 + b10
    if n == 0:
        return (b01, b10, 1.0)
    # exact two-sided binomial test on the discordant pairs
    k = min(b01, b10)
    # sum of the two tails
    tail = 0.0
    for i in range(0, k + 1):
        tail += math.comb(n, i) * (0.5 ** n)
    p = min(1.0, 2 * tail)
    return (b01, b10, p)


def mean_sd(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return (float("nan"), float("nan"))
    m = sum(xs) / len(xs)
    if len(xs) == 1:
        return (m, 0.0)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return (m, math.sqrt(var))


def fmt_ci(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k / n:.4f} [{lo:.3f}, {hi:.3f}]"


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_eval(eval_dir: Path) -> tuple[dict, dict]:
    accs: dict[str, dict[str, float]] = {}
    vecs: dict[str, dict[str, list[int]]] = {}
    for seed in SEEDS:
        names = ([f"base_s{seed}"]
                 + [f"p2_{c}_cpt_s{seed}" for c in ("h4", "h6")])
        for name in names:
            p = eval_dir / f"{name}.json"
            if p.exists():
                accs[name] = json.loads(p.read_text(encoding="utf-8"))[name]
            rp = eval_dir / f"{name}.rows.json"
            if rp.exists():
                vecs[name] = json.loads(rp.read_text(encoding="utf-8"))["vectors"][name]
    return accs, vecs


def load_screens() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for seed in SEEDS:
        p = ROOT / "runs" / "p2_screen" / f"base_s{seed}.json"
        if p.exists():
            out[str(seed)] = json.loads(p.read_text(encoding="utf-8"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="runs/p2_eval")
    ap.add_argument("--status", default="runs/p2_base_status.json")
    ap.add_argument("--out", default="runs/p2_analysis.json")
    args = ap.parse_args()

    eval_dir = ROOT / args.eval_dir
    accs, vecs = load_eval(eval_dir)
    screens = load_screens()
    status_file = ROOT / args.status
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
    read_meta = json.loads((ROOT / "data" / "p2_common" / "meta.json")
                           .read_text(encoding="utf-8"))

    valid = [s for s in SEEDS
             if str(s) in status and status[str(s)].get("status") == "valid"]
    print(f"valid bases: {valid}  (of {SEEDS})")

    # ------------------------------------------------------------------
    # manipulation checks
    # ------------------------------------------------------------------
    checks: dict[str, dict] = {}

    m0 = {}
    for s in SEEDS:
        k8 = screens.get(str(s), {}).get("k8_exact")
        m0[str(s)] = {"k8_exact": k8, "threshold": BASE_K8_MIN,
                      "pass": bool(k8 is not None and k8 >= BASE_K8_MIN)}
    checks["M0_base_competence"] = {"per_seed": m0,
                                    "pass": all(v["pass"] for v in m0.values())}
    checks["M0b_min_bases"] = {"n_valid": len(valid), "required": MIN_VALID,
                               "pass": len(valid) >= MIN_VALID}
    pre = {str(s): accs.get(f"base_s{s}", {}).get("k6") for s in SEEDS}
    checks["M1_outside_prior"] = {"base_k6": pre,
                                  "pass": all(v == T_PRE_K6 for v in pre.values()
                                              if v is not None)}
    m2 = {}
    for s in SEEDS:
        for c in ("h4", "h6"):
            name = f"p2_{c}_cpt_s{s}"
            ck = ROOT / "runs" / f"p2_{c}_cpt_s{s}" / "ckpt.pt"
            metrics = ROOT / "runs" / f"p2_{c}_cpt_s{s}" / "metrics.json"
            step = None
            has_metrics = False
            if ck.exists():
                import torch
                blob = torch.load(ck, map_location="cpu", weights_only=False)
                step = blob.get("step")
                del blob
            if metrics.exists():
                rows = json.loads(metrics.read_text(encoding="utf-8"))
                has_metrics = bool(rows) and "h4_val_exact" in rows[-1] \
                    and "replay_val_exact" in rows[-1]
            m2[name] = {"step": step, "trained_to_4999": bool(step and step >= 5000),
                        "metrics_ok": has_metrics}
    checks["M2_arms_trained"] = {"per_arm": m2,
                                 "pass": bool(m2) and all(
                                     v["trained_to_4999"] and v["metrics_ok"]
                                     for v in m2.values())}
    audit = read_meta.get("audit", {})
    checks["M3_freshness"] = {
        "query_overlap_vs_train": audit.get("query_overlap_vs_train"),
        "demo_overlap_vs_train": audit.get("demo_overlap_vs_train"),
        "read_set_audit_PASS": audit.get("PASS"),
        "pass": audit.get("PASS") is True
        and all(v == 0 for v in (audit.get("query_overlap_vs_train") or {}).values())
        and all(v == 0 for v in (audit.get("demo_overlap_vs_train") or {}).values()),
    }
    checks["M4_headroom"] = {
        "max_prompt_len": audit.get("max_prompt_len"), "block_size": 128,
        "free_slots": 128 - int(audit.get("max_prompt_len", 0)),
        "pass": bool(audit.get("max_prompt_len") is not None
                     and 128 - int(audit["max_prompt_len"]) >= 5),
    }
    n_ckpts = len(accs)
    complete = all(len(v) == len(CELLS) for v in accs.values()) and n_ckpts == 9
    checks["M5_read_complete"] = {"n_checkpoints": n_ckpts, "n_cells": len(CELLS),
                                  "pass": complete}

    # ------------------------------------------------------------------
    # the table
    # ------------------------------------------------------------------
    rows_out: list[dict] = []
    for s in SEEDS:
        b = f"base_s{s}"
        h4 = f"p2_h4_cpt_s{s}"
        h6 = f"p2_h6_cpt_s{s}"
        if b not in accs:
            continue
        k8 = screens.get(str(s), {}).get("k8_exact")
        entry = {"seed": s, "base_k8": k8, "valid": s in valid,
                 "base": accs.get(b, {}), "h4": accs.get(h4, {}),
                 "h6": accs.get(h6, {})}
        rows_out.append(entry)

    # paired tests
    paired: dict[str, dict] = {}
    for s in SEEDS:
        b, h4, h6 = f"base_s{s}", f"p2_h4_cpt_s{s}", f"p2_h6_cpt_s{s}"
        if not (b in vecs and h4 in vecs and h6 in vecs):
            continue
        cell = "k6"
        a_h4 = vecs[h4][cell]
        a_h6 = vecs[h6][cell]
        a_b = vecs[b][cell]
        paired[str(s)] = {
            "d1_vs_d2": mcnemar_exact(a_h4, a_b),
            "d0_vs_d1": mcnemar_exact(a_h6, a_h4),
            "d0_vs_d2": mcnemar_exact(a_h6, a_b),
        }

    # ------------------------------------------------------------------
    # the 5 registered predictions
    # ------------------------------------------------------------------
    preds: dict[str, dict] = {}

    def arm_acc(name: str, cell: str) -> float | None:
        return accs.get(name, {}).get(cell)

    d1_hits, d0_hits, order_hits = [], [], []
    p4_h4, p4_h6, p5_h4, p5_h6 = [], [], [], []
    for s in valid:
        h4, h6 = f"p2_h4_cpt_s{s}", f"p2_h6_cpt_s{s}"
        d1 = arm_acc(h4, "k6")
        d0 = arm_acc(h6, "k6")
        d2 = arm_acc(f"base_s{s}", "k6")
        if d1 is not None:
            d1_hits.append(d1 >= T_D1)
        if d0 is not None:
            d0_hits.append(d0 >= T_D0)
        if None not in (d1, d0, d2):
            order_hits.append(d2 < d1 < d0)
        for tag, name, bucket in (("h4", h4, p4_h4), ("h6", h6, p4_h6)):
            k6 = arm_acc(name, "k6")
            wrong = arm_acc(name, "k6_wrong")
            capped = arm_acc(name, "k6_capped")
            zeros = arm_acc(name, "k6_zeros")
            if None in (k6, wrong, capped, zeros):
                continue
            ok = (abs(wrong - k6) <= T_CTRL_DELTA
                  and abs(capped - k6) <= T_CTRL_DELTA
                  and zeros <= T_ZEROS)
            bucket.append(ok)
        for name, bucket in ((h4, p5_h4), (h6, p5_h6)):
            r = arm_acc(name, "retention")
            if r is not None:
                bucket.append(r >= T_RETENTION)

    preds["P1_capacity_d1"] = {
        "criterion": f"d1(k=6) >= {T_D1} on >= {MIN_VALID} of {len(SEEDS)} VALID bases",
        "per_valid_base": {str(s): arm_acc(f"p2_h4_cpt_s{s}", "k6") for s in valid},
        "n_hitting": sum(d1_hits), "n_valid": len(valid),
        "verdict": ("PASS" if sum(d1_hits) >= MIN_VALID
                    else ("n/a" if not d1_hits or len(valid) < MIN_VALID else "FAIL")),
    }
    preds["P2_d0_ceiling"] = {
        "criterion": f"d0(k=6) >= {T_D0} on >= {MIN_VALID} of {len(SEEDS)} VALID bases",
        "per_valid_base": {str(s): arm_acc(f"p2_h6_cpt_s{s}", "k6") for s in valid},
        "n_hitting": sum(d0_hits), "n_valid": len(valid),
        "verdict": ("PASS" if sum(d0_hits) >= MIN_VALID
                    else ("n/a" if not d0_hits or len(valid) < MIN_VALID else "FAIL")),
    }
    preds["P3_ordering"] = {
        "criterion": f"d2 < d1 < d0 on >= {MIN_VALID} of {len(SEEDS)} VALID bases",
        "per_valid_base": {
            str(s): {"d2": arm_acc(f"base_s{s}", "k6"),
                     "d1": arm_acc(f"p2_h4_cpt_s{s}", "k6"),
                     "d0": arm_acc(f"p2_h6_cpt_s{s}", "k6")} for s in valid},
        "n_hitting": sum(order_hits), "n_valid": len(valid),
        "verdict": ("PASS" if sum(order_hits) >= MIN_VALID
                    else ("n/a" if not order_hits or len(valid) < MIN_VALID else "FAIL")),
    }
    preds["P4_controls"] = {
        "criterion": (f"on >= {MIN_VALID} valid h4 arms AND >= {MIN_VALID} valid h6 arms: "
                      f"|wrong-k6| <= {T_CTRL_DELTA}, |capped-k6| <= {T_CTRL_DELTA}, "
                      f"zeros <= {T_ZEROS}"),
        "h4_arms_ok": sum(p4_h4), "h6_arms_ok": sum(p4_h6),
        "n_valid": len(valid),
        "verdict": ("PASS" if sum(p4_h4) >= MIN_VALID and sum(p4_h6) >= MIN_VALID
                    else ("n/a" if not (p4_h4 or p4_h6) or len(valid) < MIN_VALID
                          else "FAIL")),
    }
    preds["P5_retention"] = {
        "criterion": f"retention >= {T_RETENTION} on >= {MIN_VALID} valid arms of EACH curriculum",
        "h4_arms_ok": sum(p5_h4), "h6_arms_ok": sum(p5_h6),
        "n_valid": len(valid),
        "verdict": ("PASS" if sum(p5_h4) >= MIN_VALID and sum(p5_h6) >= MIN_VALID
                    else ("n/a" if not (p5_h4 or p5_h6) or len(valid) < MIN_VALID
                          else "FAIL")),
    }

    # family statistics over the VALID bases only
    fam = {}
    for label, getter in (("d2_base_k6", lambda s: arm_acc(f"base_s{s}", "k6")),
                          ("d1_h4_k6", lambda s: arm_acc(f"p2_h4_cpt_s{s}", "k6")),
                          ("d0_h6_k6", lambda s: arm_acc(f"p2_h6_cpt_s{s}", "k6")),
                          ("base_k8", lambda s: screens.get(str(s), {}).get("k8_exact"))):
        vals = [getter(s) for s in valid]
        vals = [v for v in vals if v is not None]
        m, sd = mean_sd(vals)
        fam[label] = {"per_seed": {str(s): getter(s) for s in valid},
                      "mean": m, "sd": sd, "n": len(vals)}

    # descriptive covariate correlation (3 seeds -> descriptive only)
    xs = [screens.get(str(s), {}).get("k8_exact") for s in valid]
    ys = [arm_acc(f"p2_h4_cpt_s{s}", "k6") for s in valid]
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    corr = None
    if len(pairs) >= 3:
        mx = sum(p[0] for p in pairs) / len(pairs)
        my = sum(p[1] for p in pairs) / len(pairs)
        num = sum((p[0] - mx) * (p[1] - my) for p in pairs)
        den = math.sqrt(sum((p[0] - mx) ** 2 for p in pairs)
                        * sum((p[1] - my) ** 2 for p in pairs))
        corr = num / den if den else None

    out = {"valid_bases": valid, "seeds": SEEDS, "cells": CELLS,
           "checks": checks, "predictions": preds, "family": fam,
           "paired_mcnemar_exact": paired,
           "covariate_corr_k8_vs_d1": corr,
           "covariate_note": "descriptive only (n=3)"}
    (ROOT / args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # print the report
    # ------------------------------------------------------------------
    print("\n== per-seed table (base k8 is the competence covariate) ==")
    print(f"{'seed':>7} {'k8':>6} {'d2':>7} {'d1':>7} {'d0':>7} "
          f"{'wrong':>6} {'capped':>7} {'zeros':>6} {'indist':>7} {'reten':>6}")
    for e in rows_out:
        s = e["seed"]
        b, h4, h6 = e["base"], e["h4"], e["h6"]
        print(f"{s:>7} {str(e['base_k8']):>6} "
              f"{b.get('k6', float('nan')):>7.4f} {h4.get('k6', float('nan')):>7.4f} "
              f"{h6.get('k6', float('nan')):>7.4f} {h4.get('k6_wrong', float('nan')):>6.3f} "
              f"{h4.get('k6_capped', float('nan')):>7.3f} {h4.get('k6_zeros', float('nan')):>6.3f} "
              f"{h4.get('indist', float('nan')):>7.3f} {h4.get('retention', float('nan')):>6.3f}"
              + ("" if e["valid"] else "  [VOID]"))

    print("\n== manipulation checks ==")
    for k, v in checks.items():
        print(f"  {k:24s} {'PASS' if v.get('pass') else 'FAIL'}")
        if k == "M0_base_competence":
            for s, vv in v["per_seed"].items():
                print(f"      seed {s}: k8 {vv['k8_exact']} "
                      f"(>= {vv['threshold']}: {vv['pass']})")

    print("\n== registered predictions ==")
    for k, v in preds.items():
        print(f"  {k:18s} {v['verdict']:4s}  {v['criterion']}")
        for kk, vv in v.items():
            if kk.startswith("per_valid_base"):
                for s, val in vv.items():
                    print(f"      seed {s}: {val}")

    print("\n== paired McNemar exact (same rows) ==")
    for s, v in paired.items():
        for name, (b01, b10, p) in v.items():
            print(f"  seed {s} {name:10s} b01={b01} b10={b10} p={p:.3e}")

    print("\n== family (VALID bases only) ==")
    for k, v in fam.items():
        print(f"  {k:12s} mean {v['mean']:.4f}  sd {v['sd']:.4f}  n={v['n']}")

    print(f"\nwrote {ROOT / args.out}")


if __name__ == "__main__":
    main()
