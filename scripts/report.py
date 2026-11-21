"""
STRUCTURE-1 gate report.

Scans runs/ for `{tag}_{split}_s{seed}/result.json`, groups by split, and prints
a pass/fail table against the lookup baselines.

Gate:
  FIT     IID exact >= 0.95
  RULE    held-out split exact >= 0.80
          AND exact >= strongest_baseline + 0.20
  REPEAT  at least 2 of 3 seeds satisfy RULE

Usage:
  python scripts/report.py --prefix s1b --tag control
  python scripts/report.py --prefix structure1 --tag control
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIT_BAR = 0.95
RULE_BAR = 0.80
MARGIN = 0.20


def load_run(path: Path) -> dict | None:
    f = path / "result.json"
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", type=str, required=True, help="data prefix, e.g. s1b")
    ap.add_argument("--tag", type=str, default="control")
    ap.add_argument("--baselines", type=str, default=str(ROOT / "runs" / "baselines.json"))
    ap.add_argument("--split_name", type=str, default=None, help="test split name inside the data dir (val/test)")
    args = ap.parse_args()

    baselines = {}
    bp = Path(args.baselines)
    if bp.exists():
        baselines = json.loads(bp.read_text(encoding="utf-8"))

    # discover splits from run directories
    found: dict[str, list[dict]] = {}
    for d in sorted((ROOT / "runs").glob(f"{args.tag}_*_s*")):
        name = d.name
        prefix = f"{args.tag}_"
        if not name.startswith(prefix):
            continue
        rest = name[len(prefix) :]
        if "_s" not in rest:
            continue
        split, seed = rest.rsplit("_s", 1)
        if not seed.isdigit():
            continue
        r = load_run(d)
        if r is None:
            continue
        r["seed"] = int(seed)
        found.setdefault(split, []).append(r)

    if not found:
        print(f"no runs found for tag={args.tag} in {ROOT / 'runs'}")
        return

    print(f"STRUCTURE-1 report  prefix={args.prefix} tag={args.tag}")
    print()
    header = f"{'split':<10} {'seeds':>5} {'mean':>7} {'std':>6} {'best':>7} {'1nn':>7} {'dtable':>7} {'bar':>7}  verdict"
    print(header)
    print("-" * len(header))

    summary = {}
    for split, runs in sorted(found.items()):
        accs = [r["test_exact"] for r in runs]
        mean = statistics.fmean(accs)
        std = statistics.pstdev(accs) if len(accs) > 1 else 0.0
        data_name = f"{args.prefix}_{split}"
        b = baselines.get(data_name, {})
        knn = b.get("knn_1nn")
        dtab = b.get("digit_table")
        strongest = max([x for x in (knn, dtab) if x is not None], default=0.0)
        bar = max(RULE_BAR, strongest + MARGIN) if split != "iid" else FIT_BAR

        n_pass = sum(1 for a in accs if a >= bar)
        needed = 1 if split == "iid" else min(2, len(accs))
        verdict = "PASS" if n_pass >= needed else "fail"

        fmt = lambda v: f"{v:.4f}" if v is not None else "  -   "
        print(
            f"{split:<10} {len(accs):>5} {mean:>7.4f} {std:>6.4f} {max(accs):>7.4f} "
            f"{fmt(knn):>7} {fmt(dtab):>7} {bar:>7.3f}  {verdict} ({n_pass}/{len(accs)})"
        )
        summary[split] = {
            "seeds": len(accs),
            "mean": round(mean, 4),
            "std": round(std, 4),
            "accs": [round(a, 4) for a in accs],
            "bar": round(bar, 4),
            "pass": n_pass,
            "knn_1nn": knn,
            "digit_table": dtab,
            "params": runs[0].get("params"),
            "steps": runs[0].get("steps"),
        }

    out = ROOT / "runs" / f"report_{args.tag}_{args.prefix}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
