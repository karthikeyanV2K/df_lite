"""Phase 2 runner: the 12.4M capacity test (P2_PREREG.json).

Stages (all resumable; existing outputs are skipped):
  data    OBSERVE-1 data + packing for the three new base seeds, and the one
          fresh common read set (data/p2_common, seed 20261202)
  bases   3 x 12.4M base trainings (7L / 384d / 6h), 15,000 steps
  screen  base competence: OBSERVE-1 k=8 (carries >= 3) on 500 rows
          -> runs/p2_base_status.json; fewer than 2 valid bases stops the run
  cpt     6 arms = {h4 (d1), h6 (d0)} x 3 base seeds
  eval    one-shot read of all 9 checkpoints on data/p2_common
          (k0..k6, controls, indist, retention), batched

Usage:
  python scripts/run_p2.py --stage all
  python scripts/run_p2.py --stage screen        # just re-report base validity
  python scripts/run_p2.py --stage bases --seeds 31415
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [31415, 27182, 16180]
ROW_SEED = 20261202
OBSERVE1_BASES = "2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"
BASE_STEPS = 15000
BASE_K8_MIN = 0.92
MIN_VALID = 2
# The control re-render seed registered in P2_PREREG.json (seed_ledger).
# h4_eval draws its control rewrites from one RNG seeded before the checkpoint
# loop, so every checkpoint sees byte-identical control rows.
CONTROL_SEED = 500
CURRICULA = {"h4": "data/h4_xfer", "h6": "data/h6_xfer"}


def py(*args: str) -> list[str]:
    return [sys.executable, *args]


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


def data_stage(log: Path, seeds: list[int]) -> None:
    print("\n===== Phase-2 data =====", flush=True)
    for seed in seeds:
        tag = f"s{seed}"
        data = ROOT / "data" / f"observe1_{tag}"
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

    common = ROOT / "data" / "p2_common"
    # A read set counts as present only if it exists AND passed its own
    # freshness audit. A failed audit leaves no meta.json (the generator writes
    # nothing on failure), but the check is kept explicit so a half-written or
    # hand-edited directory can never be scored.
    if common.exists():
        meta_path = common / "meta.json"
        if meta_path.exists():
            try:
                audit = json.loads(meta_path.read_text(encoding="utf-8")).get("audit", {})
            except json.JSONDecodeError:
                audit = {}
            if audit.get("PASS") is True:
                print(f"  read set exists and passed its audit: {common}", flush=True)
                return
        print(f"  read set present but NOT audit-clean -> regenerating: {common}",
              flush=True)
    run(py("data/gen_p02_common.py",
           "--out_dir", "data/p2_common",
           "--test_seed", str(ROW_SEED),
           "--n_test", "2000"), log)


def bases_stage(log: Path, device: str, seeds: list[int]) -> None:
    print("\n===== 12.4M bases =====", flush=True)
    for seed in seeds:
        out = f"runs/observe1_s{seed}_12m"
        ckpt = ROOT / out / "ckpt.pt"
        if ckpt.exists():
            # A checkpoint only counts as DONE when it reached the registered
            # step count. A partial checkpoint (an interrupted run) is RESUMED,
            # never skipped -- skipping it once stranded a base at step 3,000
            # of 15,000 and would have silently changed the experiment.
            step = None
            try:
                blob = torch.load(ckpt, map_location="cpu", weights_only=False)
                step = int(blob.get("step", 0))
                del blob
            except Exception as exc:  # noqa: BLE001
                print(f"  could not read {ckpt}: {exc}", flush=True)
            if step is not None and step >= BASE_STEPS:
                print(f"  base complete (step {step}): {out}", flush=True)
                continue
            print(f"  base PARTIAL (step {step}/{BASE_STEPS}) -> resuming: {out}",
                  flush=True)
        run(py("train/train.py",
               "--data", f"data/observe1_s{seed}",
               "--out", out,
               "--n_layer", "7", "--n_head", "6", "--n_embd", "384",
               "--block_size", "128", "--batch_size", "128",
               "--steps", str(BASE_STEPS), "--lr", "1e-3", "--warmup", "300",
               "--eval_every", "2000", "--eval_limit", "200",
               "--log_every", "1000", "--save_every", "500",
               "--seed", str(seed), "--device", device,
               "--resume"), log)


def screen_stage(log: Path, device: str, limit: int, seeds: list[int]) -> dict:
    """Base competence screen: OBSERVE-1 k=8, carries >= 3, 500 fresh rows.

    The screen is MERGED into runs/p2_base_status.json, never overwritten: the
    phase trains seeds on more than one machine (the laptop and Kaggle), so
    screening one seed must not erase the verdict of the others.

    ALL registered seeds are screened, not only the ones this invocation
    trains: the registered gate ("at least 2 of 3 bases pass M0") can only be
    decided when every base has a verdict. A base whose checkpoint is not on
    this machine yet is PENDING, never VOID -- VOID means "screened and
    failed", and a base that has not been screened yet must not be allowed to
    decide the gate.
    """
    print("\n===== base competence screen (k=8) =====", flush=True)
    out_dir = ROOT / "runs" / "p2_screen"
    out_dir.mkdir(parents=True, exist_ok=True)
    status_file = ROOT / "runs" / "p2_base_status.json"
    status: dict = {}
    if status_file.exists():
        status = json.loads(status_file.read_text(encoding="utf-8"))
    for seed in SEEDS:
        ckpt = f"runs/observe1_s{seed}_12m/ckpt.pt"
        name = f"base_s{seed}"
        out = out_dir / f"{name}.json"
        if not (ROOT / ckpt).exists():
            prior = status.get(str(seed), {})
            if prior.get("status") in ("valid", "void"):
                print(f"  s{seed}: checkpoint not on this machine, keeping the "
                      f"recorded verdict ({prior['status']})", flush=True)
                continue
            status[str(seed)] = {"status": "pending", "void": None,
                                 "screened": False,
                                 "note": "checkpoint not available on this machine"}
            print(f"  s{seed}: checkpoint missing -> PENDING (not VOID)",
                  flush=True)
            continue
        if not out.exists():
            run(py("scripts/screen_base_k8.py",
                   "--ckpt", ckpt,
                   "--observe1", "data/observe1_xfer",
                   "--limit", str(limit),
                   "--batch_size", "64",
                   "--out", str(out.relative_to(ROOT))), log)
        acc = json.loads(out.read_text(encoding="utf-8"))["k8_exact"]
        valid = bool(acc >= BASE_K8_MIN)
        status[str(seed)] = {
            "status": "valid" if valid else "VOID",
            "void": not valid,
            "screened": True,
            "observe1_k8_exact": acc,
            "quality_covariate": acc,
            "threshold": BASE_K8_MIN,
        }
        print(f"  s{seed}: k8 {acc:.4f}  -> {'valid' if valid else 'VOID'}", flush=True)

    status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
    valid = [s for s, v in status.items() if v.get("status") == "valid"]
    void = [s for s, v in status.items() if v.get("status") == "VOID"]
    pending = [s for s, v in status.items() if v.get("status") == "pending"]
    print(f"  valid={sorted(valid)}  void={sorted(void)}  pending={sorted(pending)}",
          flush=True)
    return status


def cpt_stage(log: Path, device: str, status: dict, seeds: list[int]) -> None:
    valid = [s for s, v in status.items() if v.get("status") == "valid"]
    screened = [s for s, v in status.items() if v.get("screened")]
    all_registered = set(str(s) for s in SEEDS)
    if len(valid) < MIN_VALID:
        if set(screened) >= all_registered:
            # The prereg stopping rule is decidable and it says stop.
            raise SystemExit(
                f"STOP: {len(valid)} valid base(s), the prereg requires >= "
                f"{MIN_VALID}; no CPT arm is trained (P2_PREREG stopping_rule)")
        # The phase is split across machines (laptop + Kaggle): not every base
        # is screened yet, so the registered gate cannot be decided. Train the
        # arms of the seeds that are requested and whose own base is valid; the
        # gate is enforced as soon as the last base is screened, and any arm
        # trained before then is reported void if the gate fails.
        usable = [s for s in seeds if str(s) in valid]
        missing = sorted(all_registered - set(screened))
        print(f"  WARNING: the registered gate is NOT yet decidable "
              f"(screened {sorted(screened)}, missing {missing}); "
              f"training arms for the screened valid seeds {usable} only.",
              flush=True)
        if not usable:
            print("  nothing to train yet -- waiting for the other base(s).",
                  flush=True)
            return
        seeds = usable
        valid = usable
    print(f"\n===== 6 CPT arms (valid bases {valid}) =====", flush=True)
    for curriculum, data_dir in CURRICULA.items():
        for seed in seeds:
            out = f"runs/p2_{curriculum}_cpt_s{seed}"
            if (ROOT / out / "ckpt.pt").exists():
                print(f"  checkpoint exists: {out}", flush=True)
                continue
            run(py("train/cpt_h4.py",
                   "--ckpt", f"runs/observe1_s{seed}_12m/ckpt.pt",
                   "--h4", data_dir,
                   "--replay", "data/observe1_xfer",
                   "--steps", "5000", "--batch_size", "128",
                   "--lr", "5e-4", "--warmup", "100", "--replay_frac", "0.75",
                   "--eval_every", "500", "--eval_limit", "100",
                   "--save_every", "0", "--seed", str(seed),
                   "--device", device,
                   "--out", out), log)


def eval_stage(log: Path, device: str, limit: int, seeds: list[int]) -> None:
    print("\n===== one-shot read (all 9 checkpoints) =====", flush=True)
    out_dir = ROOT / "runs" / "p2_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for seed in seeds:
        specs.append((f"base_s{seed}", f"runs/observe1_s{seed}_12m/ckpt.pt"))
        for curriculum in CURRICULA:
            specs.append((f"p2_{curriculum}_cpt_s{seed}",
                          f"runs/p2_{curriculum}_cpt_s{seed}/ckpt.pt"))
    for name, ckpt in specs:
        out = out_dir / f"{name}.json"
        rows_out = out_dir / f"{name}.rows.json"
        if out.exists() and rows_out.exists():
            print(f"  exists: {out.name}", flush=True)
            continue
        if not (ROOT / ckpt).exists():
            print(f"  MISSING checkpoint {ckpt} -- skipped", flush=True)
            continue
        run(py("eval/h4_eval.py",
               "--ckpts", f"{name}={ckpt}",
               "--data", "data/p2_common",
               "--observe1", "data/observe1_xfer",
               "--limit", str(limit),
               "--seed", str(CONTROL_SEED),
               "--batch_size", "64",
               "--out", str(out.relative_to(ROOT)),
               "--dump_rows", str(rows_out.relative_to(ROOT))), log)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage",
                    choices=["all", "data", "bases", "screen", "cpt", "eval"],
                    default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()

    log = ROOT / "runs" / "p2.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "data"):
        data_stage(log, args.seeds)
    if args.stage in ("all", "bases"):
        bases_stage(log, args.device, args.seeds)
    status = None
    if args.stage in ("all", "screen", "cpt"):
        status = screen_stage(log, args.device, args.limit, SEEDS)
    if args.stage == "screen":
        return
    if args.stage in ("all", "cpt"):
        cpt_stage(log, args.device, status or {}, args.seeds)
    if args.stage in ("all", "eval"):
        eval_stage(log, args.device, args.limit, args.seeds)
    print("\nPhase-2 stage(s) complete")


if __name__ == "__main__":
    main()
