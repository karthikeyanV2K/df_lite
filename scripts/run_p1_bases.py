"""
Phase 1, stage 1: train the three new OBSERVE-1 base checkpoints and resize
their vocabulary from 19 to 20 characters.

For each seed in {911, 5150, 2718}:
  1. generate the OBSERVE-1 data (the original recipe, the seed is the data seed)
  2. pack it
  3. train the base (the original OBSERVE-1 recipe, the seed is the training seed)
  4. resize 19 -> 20 by APPENDING '-' and run the post-resize manipulation gate

Everything is resumable: a stage whose output already exists is skipped.

Usage:
  python scripts/run_p1_bases.py
  python scripts/run_p1_bases.py --seeds 911 --stage train   # one seed, later stages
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
OBSERVE1_BASES = "2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"


def run(cmd: list[str], log: Path, allow_fail: bool = False) -> int:
    print("+ " + " ".join(cmd), flush=True)
    t0 = time.time()
    with log.open("a", encoding="utf-8") as f:
        f.write("\n+ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    print(f"  done in {dt:.0f}s", flush=True)
    if p.returncode != 0 and not allow_fail:
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(cmd)} -- see {log}")
    return p.returncode


def base_status(seeds: list[int]) -> dict:
    """The post-resize gate verdict for every base.

    A base whose gate failed is VOID: its arms are reported as void and are
    excluded from every registered criterion (P1_PREREG.json, reporting rule
    and the P2_fails precedent: "the ladder is re-run on the remaining bases
    only if >= 2 remain").
    """
    out: dict = {}
    for seed in seeds:
        rep = Path(f"runs/observe1_s{seed}_v20/resize_report.json")
        if not rep.exists():
            out[str(seed)] = {"status": "missing", "void": True}
            continue
        g = json.loads(rep.read_text(encoding="utf-8"))["gate"]
        ok = bool(g["gate_pass"])
        out[str(seed)] = {
            "status": "valid" if ok else "VOID",
            "void": not ok,
            "addition_k8_exact": g["addition_k8_exact"],
            "dash_in_prediction_rate": g["dash_in_prediction_rate"],
            "dash_argmax_rate": g["dash_argmax_rate"],
            "gate_pass": ok,
        }
    return out


def py(*args: str) -> list[str]:
    return [sys.executable, *args]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--stage", choices=["all", "data", "train", "resize"], default="all")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    log = ROOT / "runs" / "p1_bases.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        tag = f"s{seed}"
        data = ROOT / "data" / f"observe1_{tag}"
        run_dir = ROOT / "runs" / f"observe1_{tag}"
        v20_dir = ROOT / "runs" / f"observe1_{tag}_v20"

        print(f"\n===== base {tag} =====", flush=True)

        if args.stage in ("all", "data"):
            if not (data / "train.jsonl").exists():
                run(py("data/gen_observe1.py",
                       "--out_dir", f"data/observe1_{tag}",
                       "--train_bases", OBSERVE1_BASES,
                       "--test_base", "10",
                       "--cap_base", "10", "--cap_max_carries", "1",
                       "--test_min_carries", "3",
                       "--n_train", "200000", "--n_val", "5000", "--n_test", "5000",
                       "--seed", str(seed)), log)
            else:
                print(f"  data exists: {data}", flush=True)
            if not (data / "packed" / "manifest.json").exists():
                run(py("data/prepare.py", "--data", f"data/observe1_{tag}",
                       "--block_size", "128"), log)
            else:
                print(f"  packed exists: {data / 'packed'}", flush=True)

        if args.stage in ("all", "train"):
            if not (run_dir / "ckpt.pt").exists():
                run(py("train/train.py",
                       "--data", f"data/observe1_{tag}",
                       "--out", f"runs/observe1_{tag}",
                       "--n_layer", "4", "--n_head", "4", "--n_embd", "256",
                       "--block_size", "128", "--batch_size", "128",
                       "--steps", "8000", "--lr", "1e-3", "--warmup", "300",
                       "--eval_every", "2000", "--eval_limit", "200",
                       "--log_every", "1000", "--save_every", "500",
                       "--seed", str(seed), "--device", args.device), log)
            else:
                print(f"  checkpoint exists: {run_dir / 'ckpt.pt'}", flush=True)

        if args.stage in ("all", "resize"):
            if not (v20_dir / "ckpt.pt").exists():
                # A failed GATE must not abort the whole run: the remaining
                # bases are still trained and the failed one is recorded VOID.
                run(py("scripts/resize_vocab.py",
                       "--ckpt", f"runs/observe1_{tag}/ckpt.pt",
                       "--out", f"runs/observe1_{tag}_v20/ckpt.pt",
                       "--seed", str(seed),
                       "--gate_data", "data/observe1_xfer",
                       "--gate_limit", "500",
                       "--device", args.device), log, allow_fail=True)
            else:
                print(f"  resized checkpoint exists: {v20_dir / 'ckpt.pt'}", flush=True)
            rep = json.loads((v20_dir / "resize_report.json").read_text(encoding="utf-8"))
            g = rep["gate"]
            if g["gate_pass"]:
                print(f"  post-resize gate: PASS "
                      f"(addition k8 {g['addition_k8_exact']:.4f}, "
                      f"dash {g['dash_in_prediction_rate']:.4%})", flush=True)
            else:
                print(f"  post-resize gate: **FAIL -> this base is VOID** "
                      f"(addition k8 {g['addition_k8_exact']:.4f} < 0.95, "
                      f"dash {g['dash_in_prediction_rate']:.4%}); "
                      f"its arms are reported as void and excluded from every "
                      f"registered criterion", flush=True)

    status = base_status(args.seeds)
    (ROOT / "runs" / "p1_base_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8")
    valid = [s for s, v in status.items() if not v["void"]]
    void = [s for s, v in status.items() if v["void"]]
    print(f"\nbase status: valid={valid}  void={void}")
    if len(valid) < 2:
        print("*** fewer than 2 valid bases remain: P1_PREREG.json's P2_fails "
              "precedent says Phase 1 is NOT RUNNABLE and must be reported so ***")

    print("\nall base stages complete")


if __name__ == "__main__":
    main()
