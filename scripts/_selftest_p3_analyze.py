"""Synthetic smoke test for scripts/p3_analyze.py (no Kaggle output needed)."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = ([f"test_{f}_len{n}" for f in ("D", "ID") for n in range(2, 9)]
         + ["test_ctrl_copy", "test_ctrl_sort"])


def golds(data: Path, limit: int) -> dict[str, list[str]]:
    out = {}
    for c in CELLS:
        rows = [json.loads(l) for l in
                (data / c / "test.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()]
        out[c] = [r["answer"].strip() for r in rows[:limit]]
    return out


def make_model(g: dict, plan: dict, limit: int) -> dict:
    results, total = {}, 0
    for cell in CELLS:
        k = int(round(plan.get(cell, 0.0) * limit))
        preds = list(g[cell])
        for i in range(k, limit):
            preds[i] = "zzz wrong"
        entry = {"exact": k / limit, "n": limit, "correct": k, "pred": preds}
        if cell == "test_ctrl_copy":
            entry["reversed_rate"] = 0.05
        results[cell] = entry
        total += k
    return {"ckpt": "synthetic", "step": 5000, "config": {}, "results": results}


def main() -> None:
    data = ROOT / "data/p3_common"
    g = golds(data, 500)
    tmp = Path(tempfile.mkdtemp(prefix="p3_an_"))
    try:
        for label in ("main", "acc1"):
            (tmp / label / "dflite/runs/p3_eval").mkdir(parents=True)
        plans = {
            "base": {},
            "d1_s777001": {c: 0.84 for c in ("test_D_len8",)},
            "d0_s777001": {c: 0.95 for c in ("test_D_len8",)},
            "d1_s777002": {c: 0.86 for c in ("test_D_len8",)},
            "d0_s777002": {c: 0.96 for c in ("test_D_len8",)},
        }
        # fill: every other length at a middling rate, controls
        for name in plans:
            for c in CELLS:
                if c in plans[name]:
                    continue
                if c.startswith("test_D_len") or c.startswith("test_ID_len"):
                    plans[name][c] = 0.3 if name == "base" else 0.6
                elif c == "test_ctrl_copy":
                    plans[name][c] = 0.9 if name != "base" else 0.1
                else:
                    plans[name][c] = 0.05
        plans["d1_s777001"]["test_ID_len8"] = 0.80
        plans["d1_s777002"]["test_ID_len8"] = 0.82
        plans["d0_s777001"]["test_ID_len8"] = 0.93
        plans["d0_s777002"]["test_ID_len8"] = 0.94
        plans["base"]["test_D_len8"] = 0.02
        plans["base"]["test_ID_len8"] = 0.02

        for label, names in (("main", ["base", "d1_s777001", "d0_s777001"]),
                             ("acc1", ["d1_s777002", "d0_s777002"])):
            payload = {"meta": {"limit": 500, "cells": CELLS},
                       "models": {n: make_model(g, plans[n], 500) for n in names}}
            f = tmp / label / "dflite/runs/p3_eval" / f"{label}.json"
            f.write_text(json.dumps(payload), encoding="utf-8")
            (tmp / label / "dflite/runs/base_english.json").write_text(json.dumps(
                {"english_val_loss": 3.5157 if label == "main" else 3.5160}),
                encoding="utf-8")
            for n in names:
                if n == "base":
                    continue
                d = tmp / label / "dflite/runs" / f"p3_{n[0:2]}_cpt_s{n.split('_s')[1]}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "metrics.json").write_text(json.dumps(
                    [{"step": 0, "english_val_loss": 3.5158},
                     {"step": 4999, "english_val_loss": 3.5299}]), encoding="utf-8")

        # R0: the base's first 100 predictions, copied
        base_payload = json.loads((tmp / "main/dflite/runs/p3_eval/main.json")
                                  .read_text(encoding="utf-8"))
        r0 = {"meta": {"limit": 100}, "models": {"base": json.loads(json.dumps(
            base_payload["models"]["base"]))}}
        for c in CELLS:
            r0["models"]["base"]["results"][c]["pred"] = \
                base_payload["models"]["base"]["results"][c]["pred"][:100]
            r0["models"]["base"]["results"][c]["n"] = 100
        (tmp / "acc1/dflite/runs/p3_eval/base_r0.json").write_text(
            json.dumps(r0), encoding="utf-8")

        import subprocess
        import sys
        cmd = [sys.executable, "scripts/p3_analyze.py",
               "--main_dir", str(tmp / "main"), "--acc1_dir", str(tmp / "acc1"),
               "--out", str(tmp / "analysis.json")]
        print("+", " ".join(cmd))
        rc = subprocess.call(cmd, cwd=ROOT)
        print("rc", rc)
        if rc == 0:
            out = json.loads((tmp / "analysis.json").read_text(encoding="utf-8"))
            print("verdicts:", {k: v["verdict"] for k, v in out["predictions"].items()})
            print("R0 accepted:", out["manipulation_checks"]["R0_session_homogeneity"]["accepted"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
