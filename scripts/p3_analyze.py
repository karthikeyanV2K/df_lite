"""Score the Phase-3 one-shot read against P3_PREREG.json (incl. amendment A3).

Inputs are the downloaded outputs of the two arm kernels:

    kaggle/out_p3_main/dflite/runs/...   (base + d1/d0 seed 777001)
    kaggle/out_p3_acc1/dflite/runs/...   (d1/d0 seed 777002, base_r0)

Every eval JSON stores the per-row predictions, so the paired tests and the
R0 session-homogeneity check are computed here from the SAME rows, not from
summary rates.

Usage:
    python scripts/p3_analyze.py \
        --main_dir kaggle/out_p3_main --acc1_dir kaggle/out_p3_acc1 \
        --out runs/p3_analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS = ([f"test_{f}_len{n}" for f in ("D", "ID") for n in range(2, 9)]
         + ["test_ctrl_copy", "test_ctrl_sort"])
L8 = ("test_D_len8", "test_ID_len8")
ARMS = {"d1": ("d1_s777001", "d1_s777002"),
        "d0": ("d0_s777001", "d0_s777002")}


# ---------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar on paired booleans."""
    if len(a) != len(b):
        raise SystemExit(f"paired lengths differ: {len(a)} vs {len(b)}")
    n01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    n10 = sum(1 for x, y in zip(a, b) if x and (not y))
    m = n01 + n10
    if m == 0:
        return {"b": n10, "c": n01, "p": 1.0}
    k = min(n01, n10)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m)
    return {"b": n10, "c": n01, "p": min(1.0, 2 * tail)}


# ---------------------------------------------------------------- loading
def find(root: Path, pattern: str) -> list[Path]:
    return sorted(root.glob(f"**/{pattern}"))


def load_models(main_dir: Path, acc1_dir: Path) -> tuple[dict, dict, dict]:
    models: dict[str, dict] = {}
    meta: dict = {}
    where: dict[str, str] = {}
    for label, d in (("main", main_dir), ("acc1", acc1_dir)):
        for p in find(d, "runs/p3_eval/*.json"):
            if p.name == "base_r0.json":
                continue          # the R0 control is handled separately
            payload = json.loads(p.read_text(encoding="utf-8"))
            for name, entry in payload["models"].items():
                if name in models:
                    raise SystemExit(f"duplicate model name {name} ({p})")
                models[name] = entry
                where[name] = f"{label}:{p.relative_to(d).as_posix()}"
            if p.name != "base_r0.json":
                meta[label] = payload["meta"]
    return models, meta, where


def load_run_files(main_dir: Path, acc1_dir: Path) -> dict:
    out: dict = {"base_english": {}, "metrics": {}, "run_meta": {}}
    for label, d in (("main", main_dir), ("acc1", acc1_dir)):
        for p in find(d, "runs/base_english.json"):
            out["base_english"][label] = json.loads(p.read_text(encoding="utf-8"))
        for p in find(d, "runs/p3_*/metrics.json"):
            out["metrics"][p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
        for p in find(d, "runs/run_meta.json"):
            out["run_meta"][label] = json.loads(p.read_text(encoding="utf-8"))
    return out


def load_golds(data: Path, limit: int) -> dict[str, list[str]]:
    golds = {}
    for cell in CELLS:
        rows = [json.loads(l) for l in
                (data / cell / "test.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()]
        golds[cell] = [r["answer"].strip() for r in rows[:limit]]
    return golds


# ---------------------------------------------------------------- scoring
def model_stats(models: dict, golds: dict, limit: int) -> dict:
    stats = {}
    for name, entry in models.items():
        cells = {}
        for cell in CELLS:
            pred = entry["results"][cell]["pred"]
            gold = golds[cell]
            if len(pred) != limit or len(gold) != limit:
                raise SystemExit(f"{name}/{cell}: pred {len(pred)} gold {len(gold)} "
                                 f"!= limit {limit}")
            flags = [p == g for p, g in zip(pred, gold)]
            k = sum(flags)
            lo, hi = wilson(k, limit)
            cells[cell] = {"correct": k, "n": limit, "exact": k / limit,
                           "ci95": [lo, hi], "flags": flags}
            rev = entry["results"][cell].get("reversed_rate")
            if rev is not None:
                cells[cell]["reversed_rate"] = rev
        l8 = [f for c in L8 for f in cells[c]["flags"]]
        stats[name] = {"cells": cells,
                       "L8": {"correct": sum(l8), "n": len(l8),
                              "exact": sum(l8) / len(l8),
                              "ci95": list(wilson(sum(l8), len(l8))),
                              "flags": l8},
                       "source": entry}
    return stats


def arm_metric(metrics: dict, arm: str) -> dict | None:
    cur, _, seed = arm.partition("_s")
    rows = metrics.get(f"p3_{cur}_cpt_s{seed}")
    return rows[-1] if rows else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main_dir", default="kaggle/out_p3_main")
    ap.add_argument("--acc1_dir", default="kaggle/out_p3_acc1")
    ap.add_argument("--data", default="data/p3_common")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--out", default="runs/p3_analysis.json")
    args = ap.parse_args()

    main_dir = ROOT / args.main_dir
    acc1_dir = ROOT / args.acc1_dir
    data = ROOT / args.data

    models, read_meta, where = load_models(main_dir, acc1_dir)
    runs = load_run_files(main_dir, acc1_dir)
    golds = load_golds(data, args.limit)
    stats = model_stats(models, golds, args.limit)

    pre_eng = {}
    for label, payload in runs["base_english"].items():
        pre_eng[label] = payload["english_val_loss"]
    if len(set(round(v, 9) for v in pre_eng.values())) > 1:
        print(f"WARNING: the two sessions' base English losses differ: {pre_eng}")
    pre = sorted(pre_eng.values())[0] if pre_eng else None

    def l8(name: str) -> float:
        return stats[name]["L8"]["exact"]

    def flags(name: str, cells: tuple[str, ...] = L8) -> list[bool]:
        return [f for c in cells for f in stats[name]["cells"][c]["flags"]]

    base_names = [n for n in stats if n == "base"]
    base = base_names[0] if base_names else None
    d2 = l8(base) if base else None

    # ---------------- registered predictions
    preds: dict[str, dict] = {}

    d1_seeds = [n for n in ARMS["d1"] if n in stats]
    d0_seeds = [n for n in ARMS["d0"] if n in stats]
    missing = [n for n in ARMS["d1"] + ARMS["d0"] if n not in stats]

    preds["P1_d1_length_axis"] = {
        "criterion": "d1 exact on L*=8 (D+ID pooled, 1000 rows) >= 0.80 on BOTH seeds",
        "per_seed": {n: l8(n) for n in d1_seeds},
        "missing": missing,
        "verdict": ("n/a" if missing or len(d1_seeds) < 2 else
                    "PASS" if all(l8(n) >= 0.80 for n in d1_seeds) else "FAIL"),
    }
    preds["P2_d0_ceiling"] = {
        "criterion": "d0 exact on L*=8 (D+ID pooled) >= 0.90 on BOTH seeds",
        "per_seed": {n: l8(n) for n in d0_seeds},
        "missing": missing,
        "verdict": ("n/a" if missing or len(d0_seeds) < 2 else
                    "PASS" if all(l8(n) >= 0.90 for n in d0_seeds) else "FAIL"),
    }
    ordering = {}
    if base:
        for n in d1_seeds + d0_seeds:
            ordering[n] = {"d2": d2, "arm": l8(n),
                           "holds": bool(d2 < l8(n))}
        holds = {}
        for seed in ("777001", "777002"):
            d1n, d0n = f"d1_s{seed}", f"d0_s{seed}"
            if d1n in stats and d0n in stats:
                holds[seed] = bool(d2 < l8(d1n) < l8(d0n))
        preds["P3_ordering"] = {
            "criterion": "d2 < d1 < d0 on L*=8 on BOTH seeds",
            "d2": d2, "per_seed": holds,
            "verdict": ("n/a" if len(holds) < 2 else
                        "PASS" if all(holds.values()) else "FAIL"),
        }
    else:
        preds["P3_ordering"] = {"verdict": "n/a", "reason": "base read missing"}

    p4_rows = {}
    for arm in ("d1", "d0"):
        for n in ARMS[arm]:
            if n not in stats:
                continue
            d8 = stats[n]["cells"]["test_D_len8"]["exact"]
            id8 = stats[n]["cells"]["test_ID_len8"]["exact"]
            rev = stats[n]["cells"]["test_ctrl_copy"].get("reversed_rate")
            p4_rows[n] = {"D8": d8, "ID8": id8, "abs_diff": abs(id8 - d8),
                          "ctrl_copy_reversed_rate": rev,
                          "surface_ok": abs(id8 - d8) <= 0.10,
                          "control_ok": (rev is not None and rev <= 0.20)}
    p4_ok = (len(p4_rows) == 4 and all(r["surface_ok"] and r["control_ok"]
                                       for r in p4_rows.values()))
    preds["P4_controls"] = {
        "criterion": "both seeds x both curricula: |ID-D| <= 0.10 on L*=8 AND "
                     "wrong-instruction reversed rate <= 0.20",
        "rows": p4_rows,
        "verdict": "n/a" if len(p4_rows) < 4 else ("PASS" if p4_ok else "FAIL"),
    }

    p5_rows = {}
    for arm in ("d1", "d0"):
        for n in ARMS[arm]:
            m = arm_metric(runs["metrics"], n)
            if m is None or pre is None:
                continue
            delta = m["english_val_loss"] - pre
            p5_rows[n] = {"pre": pre, "post": m["english_val_loss"],
                          "delta": delta, "ok": delta <= 0.05}
    preds["P5_retention"] = {
        "criterion": "post - pre English val loss <= +0.05 nats for EVERY arm",
        "rows": p5_rows,
        "verdict": ("n/a" if len(p5_rows) < 4 else
                    "PASS" if all(r["ok"] for r in p5_rows.values()) else "FAIL"),
    }

    m1 = {"base_L8": d2,
          "kill": (d2 is not None and d2 >= 0.50),
          "note": "M1 kill condition: if the base already reverses length 8, "
                  "no curriculum claim is made"}
    m6 = {"same_as": "P5_retention", "rows": p5_rows}

    # ---------------- R0 session homogeneity
    r0 = {"available": False}
    r0_payloads = find(acc1_dir, "runs/p3_eval/base_r0.json")
    if base and r0_payloads:
        r0_models = json.loads(r0_payloads[0].read_text(encoding="utf-8"))["models"]
        r0m = r0_models.get("base") or next(iter(r0_models.values()))
        per_cell = {}
        total_same = total = 0
        ok_cells = True
        for cell in CELLS:
            a = stats[base]["cells"][cell]["flags"]
            p500 = models[base]["results"][cell]["pred"]
            p100 = r0m["results"][cell]["pred"]
            same = sum(1 for x, y in zip(p500[:len(p100)], p100) if x == y)
            n = len(p100)
            acc500 = sum(a[:n]) / n
            acc_r0 = sum(1 for x, y in zip(p100, golds[cell][:n]) if x == y) / n
            per_cell[cell] = {"n": n, "same": same,
                              "agreement": same / n,
                              "base_first_n": acc500, "r0": acc_r0,
                              "abs_diff": abs(acc500 - acc_r0)}
            ok_cells &= abs(acc500 - acc_r0) <= 0.03
            total_same += same
            total += n
        agreement = total_same / total
        r0 = {"available": True, "n_rows": total, "agreement": agreement,
              "per_cell": per_cell,
              "row_ok": agreement >= 0.99,
              "cell_ok": ok_cells,
              "accepted": bool(agreement >= 0.99 and ok_cells),
              "rule": "A3: agreement >= 0.99 over 1,600 rows AND every cell's "
                      "exact rate within 0.03; else the read is redone centrally"}

    # ---------------- family summary + paired tests
    family = {}
    for arm in ("d1", "d0"):
        vals = [l8(n) for n in ARMS[arm] if n in stats]
        if vals:
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
            family[arm] = {"seeds": vals, "mean": mean, "sd": sd}
    paired = {}
    if base:
        for seed in ("777001", "777002"):
            for arm in ("d1", "d0"):
                n = f"{arm}_s{seed}"
                if n in stats:
                    paired[f"{n}_vs_base_L8"] = mcnemar_exact(flags(n), flags(base))
        for seed in ("777001", "777002"):
            a, b = f"d1_s{seed}", f"d0_s{seed}"
            if a in stats and b in stats:
                paired[f"d0_vs_d1_s{seed}_L8"] = mcnemar_exact(flags(b), flags(a))

    table = {}
    for name in stats:
        table[name] = {c: {"exact": round(stats[name]["cells"][c]["exact"], 4),
                           "ci95": [round(x, 4) for x in stats[name]["cells"][c]["ci95"]],
                           **({"reversed_rate":
                               round(stats[name]["cells"][c]["reversed_rate"], 4)}
                              if "reversed_rate" in stats[name]["cells"][c] else {})}
                      for c in CELLS}
        table[name]["L8_pooled"] = {"exact": round(l8(name), 4),
                                   "ci95": [round(x, 4) for x in stats[name]["L8"]["ci95"]],
                                   "correct": stats[name]["L8"]["correct"],
                                   "n": stats[name]["L8"]["n"]}

    out = {
        "meta": {"limit": args.limit, "cells": CELLS,
                 "data": str(data.relative_to(ROOT)),
                 "models": sorted(stats), "sources": where,
                 "read_meta": read_meta,
                 "pre_cpt_english": pre_eng,
                 "base_english_files": list(runs["base_english"]),
                 "run_meta": runs["run_meta"]},
        "table": table,
        "predictions": preds,
        "manipulation_checks": {"M1_prior_confound": m1, "M6_retention": m6,
                                "R0_session_homogeneity": r0},
        "family": family,
        "paired_mcnemar": paired,
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ---------------- report
    print(f"models: {sorted(stats)}")
    print(f"pre-CPT English val loss: {pre_eng}")
    print()
    head = f"{'model':14s}" + "".join(f"{n:>8d}" for n in range(2, 9)) + \
           f"{'L8':>8s}{'ctrl_cp':>9s}{'rev':>7s}{'ctrl_srt':>9s}"
    print(head)
    for name in sorted(stats):
        cs = stats[name]["cells"]

        def rate(cell):
            return cs[cell]["exact"]
        line = f"{name:14s}" + "".join(f"{rate(f'test_D_len{n}'):8.3f}" for n in range(2, 9))
        line += f"{l8(name):8.3f}{rate('test_ctrl_copy'):9.3f}"
        line += f"{cs['test_ctrl_copy'].get('reversed_rate', float('nan')):7.3f}"
        line += f"{rate('test_ctrl_sort'):9.3f}"
        print(line)
    print()
    for k, v in preds.items():
        print(f"{k:22s} {v['verdict']}")
    print()
    print("family (L8 pooled):", {k: {kk: round(vv, 4) if isinstance(vv, float)
                                      else vv for kk, vv in v.items()}
                                  for k, v in family.items()})
    print("M1 base L8:", None if d2 is None else round(d2, 4),
          "kill" if m1["kill"] else "no kill")
    print("R0:", {k: v for k, v in r0.items() if k in ("available", "agreement",
                                                       "accepted", "n_rows")})
    print("paired:", {k: {"b": v["b"], "c": v["c"], "p": float(f"{v['p']:.3g}")}
                      for k, v in paired.items()})
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
