"""
Phase 1, stage 2: the 12 subtraction CPT arms, then the one-shot common-row read.

Stages (each resumable, each skipped if its output already exists):
  data    the 4 curricula (data/sub{1,2,3,3v1}_xfer) and the common row set
          (data/sub_common)
  cpt     12 arms: sub{1,2,3,3v1}_cpt_s{911,5150,2718}
  eval    12 arm evaluations + 3 base evaluations on the common rows

Usage:
  python scripts/run_p1.py --stage data
  python scripts/run_p1.py --stage cpt
  python scripts/run_p1.py --stage eval
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [911, 5150, 2718]
CURRICULA = {
    "sub1": {"seed": 20261124, "cols": 1, "value": 2},
    "sub2": {"seed": 20261125, "cols": 2, "value": 2},
    "sub3": {"seed": 20261126, "cols": 3, "value": 2},
    "sub3v1": {"seed": 20261127, "cols": 3, "value": 1},
}
ROW_SEED = 20261123
ROW_SEED_D1 = 20261128
BASE_CELLS = ["k0", "k1", "k2", "k3", "k5", "k6",
              "strat_b1", "strat_b2",
              "k6_wrong", "k6_capped", "k6_zeros",
              "indist", "indist_nat", "retention"]
D1_CELLS = ["strat_b1", "strat_b2"]


def run(cmd: list[str], log: Path) -> None:
    print("+ " + " ".join(cmd), flush=True)
    t0 = time.time()
    with log.open("a", encoding="utf-8") as f:
        f.write("\n+ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    print(f"  done in {dt:.0f}s", flush=True)
    if p.returncode != 0:
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(cmd)} -- see {log}")


def py(*args: str) -> list[str]:
    return [sys.executable, *args]


def base_status() -> dict[str, str]:
    """seed -> 'valid' | 'VOID', from the post-resize manipulation gates.

    A base whose gate failed has VOID arms (P1_PREREG.json, reporting rule
    and the P2_fails precedent). Its arms are still TRAINED and SCORED (the
    registered default is "all 12 arms are trained and scored"), but their
    evaluations go to a separate directory so they cannot contaminate the
    primary, criterion-bearing analysis.
    """
    f = ROOT / "runs" / "p1_base_status.json"
    if not f.exists():
        print("  WARNING: runs/p1_base_status.json is missing; assuming all bases valid")
        return {str(s): "valid" for s in SEEDS}
    blob = json.loads(f.read_text(encoding="utf-8"))
    return {k: ("VOID" if v.get("void") else "valid") for k, v in blob.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "data", "cpt", "eval"], default="all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()

    log = ROOT / "runs" / "p1.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "data"):
        print("\n===== curricula =====", flush=True)
        for tag, spec in CURRICULA.items():
            out_dir = f"data/{tag}_xfer"
            if (ROOT / out_dir / "meta.json").exists():
                print(f"  {out_dir} exists", flush=True)
                continue
            run(py("data/gen_sub.py",
                   "--out_dir", out_dir,
                   "--n_train", "100000", "--n_val", "5000",
                   "--ks_test", "0", "--n_test", "500",
                   "--max_borrow_cols_train", str(spec["cols"]),
                   "--max_borrow_value_train", str(spec["value"]),
                   "--seed", str(spec["seed"])), log)

        common = "data/sub_common"
        forbid = ["data/sub1_xfer", "data/sub2_xfer", "data/sub3_xfer", "data/sub3v1_xfer"]
        if not (ROOT / common / "meta.json").exists():
            run(py("data/gen_sub.py",
                   "--out_dir", common,
                   "--n_train", "0", "--n_val", "0",
                   "--ks_test", "0,1,2,3,4,5,6", "--n_test", "2000",
                   "--test_all_borrow", "--indist_natural",
                   "--forbid_from", *forbid,
                   "--seed", str(ROW_SEED)), log)
        else:
            print(f"  {common} exists", flush=True)

        # the demo-controlled row set (pre-registered amendment A3):
        # every DEMO borrow value is exactly 1, every QUERY borrow value is free.
        common_d1 = "data/sub_common_d1"
        if not (ROOT / common_d1 / "meta.json").exists():
            run(py("data/gen_sub.py",
                   "--out_dir", common_d1,
                   "--n_train", "0", "--n_val", "0",
                   "--ks_test", "6", "--n_test", "2000",
                   "--test_all_borrow",
                   "--demo_borrow_value", "1",
                   "--forbid_from", *forbid, common,
                   "--seed", str(ROW_SEED_D1)), log)
        else:
            print(f"  {common_d1} exists", flush=True)

    if args.stage in ("all", "cpt"):
        print("\n===== 12 CPT arms =====", flush=True)
        for tag in CURRICULA:
            for seed in SEEDS:
                out_dir = f"runs/{tag}_cpt_s{seed}"
                if (ROOT / out_dir / "ckpt.pt").exists():
                    print(f"  {out_dir} exists", flush=True)
                    continue
                run(py("train/cpt_h4.py",
                       "--ckpt", f"runs/observe1_s{seed}_v20/ckpt.pt",
                       "--h4", f"data/{tag}_xfer",
                       "--replay", "data/observe1_xfer",
                       "--steps", "5000", "--batch_size", "128",
                       "--lr", "5e-4", "--warmup", "100",
                       "--replay_frac", "0.75",
                       "--eval_every", "500", "--eval_limit", "200",
                       "--save_every", "1000",
                       "--seed", str(seed),
                       "--device", args.device,
                       "--out", out_dir), log)

    if args.stage in ("all", "eval"):
        print("\n===== the one-shot common-row read =====", flush=True)
        status = base_status()
        print("  base status:", status, flush=True)
        for tag in CURRICULA:
            for seed in SEEDS:
                name = f"{tag}_cpt_s{seed}"
                void = status.get(str(seed)) == "VOID"
                # a VOID arm's evaluation is written to its own directory and is
                # excluded from every registered criterion (amendment A5)
                primary = "runs/p1_eval_void" if void else "runs/p1_eval"
                primary_d1 = "runs/p1_eval_void_d1" if void else "runs/p1_eval_d1"
                out_json = f"{primary}/{name}.json"
                if (ROOT / out_json).exists():
                    print(f"  {out_json} exists", flush=True)
                else:
                    run(py("eval/sub_eval.py",
                           "--ckpts", f"{name}=runs/{name}/ckpt.pt",
                           "--data", "data/sub_common",
                           "--observe1", "data/observe1_xfer",
                           "--limit", str(args.limit),
                           "--device", args.device,
                           "--out", out_json), log)
                out_json_d1 = f"{primary_d1}/{name}.json"
                if (ROOT / out_json_d1).exists():
                    print(f"  {out_json_d1} exists", flush=True)
                else:
                    run(py("eval/sub_eval.py",
                           "--ckpts", f"{name}=runs/{name}/ckpt.pt",
                           "--data", "data/sub_common_d1",
                           "--observe1", "data/observe1_xfer",
                           "--limit", str(args.limit),
                           "--cells", *D1_CELLS,
                           "--device", args.device,
                           "--out", out_json_d1), log)

        for seed in SEEDS:
            name = f"base_s{seed}"
            void = status.get(str(seed)) == "VOID"
            primary = "runs/p1_eval_void" if void else "runs/p1_eval"
            primary_d1 = "runs/p1_eval_void_d1" if void else "runs/p1_eval_d1"
            out_json = f"{primary}/{name}.json"
            if (ROOT / out_json).exists():
                print(f"  {out_json} exists", flush=True)
            else:
                run(py("eval/sub_eval.py",
                       "--ckpts", f"{name}=runs/observe1_s{seed}_v20/ckpt.pt",
                       "--data", "data/sub_common",
                       "--observe1", "data/observe1_xfer",
                       "--limit", str(args.limit),
                       "--cells", *BASE_CELLS,
                       "--device", args.device,
                       "--out", out_json), log)
            out_json_d1 = f"{primary_d1}/{name}.json"
            if (ROOT / out_json_d1).exists():
                print(f"  {out_json_d1} exists", flush=True)
            else:
                run(py("eval/sub_eval.py",
                       "--ckpts", f"{name}=runs/observe1_s{seed}_v20/ckpt.pt",
                       "--data", "data/sub_common_d1",
                       "--observe1", "data/observe1_xfer",
                       "--limit", str(args.limit),
                       "--cells", *D1_CELLS,
                       "--device", args.device,
                       "--out", out_json_d1), log)

    print("\nstage complete")


if __name__ == "__main__":
    main()
