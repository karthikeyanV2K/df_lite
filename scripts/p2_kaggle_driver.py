"""Kaggle driver for the Phase-2 capacity test (P2_PREREG.json).

Runs inside a Kaggle notebook (T4 x2) and trains the seeds that were assigned
to Kaggle. It is deliberately written as a repo file (not notebook prose) so the
exact command is version-controlled and reproducible.

Two stages, so the REGISTERED stopping rule is honoured literally
(P2_PREREG stopping_rule + amendment A3):

  stage `bases`
      1. regenerate the shared data with the EXACT registered parameters
         (`data/observe1_xfer`, `data/h4_xfer`, `data/h6_xfer`) -- the
         generators are seeded, so these are byte-identical to the laptop
         copies;
      2. generate and pack each seed's own base data;
      3. train each seed's 12.4M base (15,000 steps);
      4. screen each base (OBSERVE-1 k=8, carries >= 3, 500 rows);
      5. apply the REGISTERED gate -- the screen of the seed that was screened
         on the other machine is passed in; if fewer than `--min_valid` bases
         pass, the verdict is STOP and NO arm is trained;
      6. write the gate verdict to `runs/p2_gate.json`.

  stage `arms`
      7. read the gate verdict; abort unless it is PASS;
      8. copy the base checkpoints from the upstream kernel output (`--base_src`);
      9. train the two CPT arms per valid seed (5,000 steps each);
     10. write `p2_kaggle_summary.json` listing every artefact.

With two GPUs the per-seed pipelines run concurrently (one GPU each); with one
GPU they run sequentially. Nothing about the training commands changes.

    # kernel A
    python scripts/p2_kaggle_driver.py --stage bases --seeds 27182 16180 \
        --screen_other 31415:1.0
    # kernel B (after kernel A completed)
    python scripts/p2_kaggle_driver.py --stage arms --seeds 27182 16180 \
        --base_src /kaggle/input/p2-bases
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBSERVE1_BASES = "2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"
BASE_STEPS = 15000
BASE_K8_MIN = 0.92
GATE_FILE = "runs/p2_gate.json"


def sh(cmd: list[str], log: Path, env: dict | None = None,
       label: str = "") -> int:
    t0 = time.time()
    print(f"+ {label or ' '.join(cmd)}", flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n+ {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           env=env)
    print(f"  -> rc={p.returncode} in {time.time() - t0:.0f}s", flush=True)
    return p.returncode


def sh_waves(cmds: list[tuple[list[str], str]], log: Path,
             gpus: list[str]) -> list[int]:
    """Run the commands in waves of len(gpus), one GPU per command in a wave."""
    rcs: list[int] = []
    wave_size = max(1, len(gpus))
    for start in range(0, len(cmds), wave_size):
        wave = cmds[start:start + wave_size]
        procs = []
        for (cmd, label), gpu in zip(wave, gpus):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu
            t0 = time.time()
            print(f"+ [gpu {gpu}] {label or ' '.join(cmd)}", flush=True)
            f = log.open("a", encoding="utf-8")
            f.write(f"\n+ [gpu {gpu}] {' '.join(cmd)}\n")
            f.flush()
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=f,
                                 stderr=subprocess.STDOUT, env=env)
            procs.append((p, f, time.time(), label))
        for p, f, t0, label in procs:
            rc = p.wait()
            f.close()
            print(f"  -> [done] {label}: rc={rc} in {time.time() - t0:.0f}s",
                  flush=True)
            rcs.append(rc)
    return rcs


def gen_shared_data(log: Path) -> None:
    print("\n== shared data (regenerate with the registered parameters) ==",
          flush=True)
    if not (ROOT / "data/observe1_xfer/train.jsonl").exists():
        sh([sys.executable, "data/gen_observe1.py",
            "--out_dir", "data/observe1_xfer",
            "--train_bases", OBSERVE1_BASES,
            "--test_base", "10", "--cap_base", "10", "--cap_max_carries", "1",
            "--test_min_carries", "3",
            "--n_train", "200000", "--n_val", "5000", "--n_test", "5000",
            "--seed", "1337"], log, label="gen observe1_xfer")
    else:
        print("  observe1_xfer exists", flush=True)
    if not (ROOT / "data/h4_xfer/train.jsonl").exists():
        sh([sys.executable, "data/gen_h4.py", "--out_dir", "data/h4_xfer"],
           log, label="gen h4_xfer (d1 curriculum, <=1 carry)")
    else:
        print("  h4_xfer exists", flush=True)
    if not (ROOT / "data/h6_xfer/train.jsonl").exists():
        sh([sys.executable, "data/gen_h4.py", "--out_dir", "data/h6_xfer",
            "--max_carries_train", "3", "--max_carries_indist", "3"],
           log, label="gen h6_xfer (d0 curriculum, natural)")
    else:
        print("  h6_xfer exists", flush=True)


def gen_seed_data(seed: int, log: Path) -> None:
    d = ROOT / "data" / f"observe1_s{seed}"
    if not (d / "train.jsonl").exists():
        sh([sys.executable, "data/gen_observe1.py",
            "--out_dir", f"data/observe1_s{seed}",
            "--train_bases", OBSERVE1_BASES,
            "--test_base", "10", "--cap_base", "10", "--cap_max_carries", "1",
            "--test_min_carries", "3",
            "--n_train", "200000", "--n_val", "5000", "--n_test", "5000",
            "--seed", str(seed)], log, label=f"gen observe1_s{seed}")
    if not (d / "packed" / "manifest.json").exists():
        sh([sys.executable, "data/prepare.py", "--data", f"data/observe1_s{seed}",
            "--block_size", "128"], log, label=f"pack observe1_s{seed}")


def base_cmd(seed: int) -> list[str]:
    return [sys.executable, "train/train.py",
            "--data", f"data/observe1_s{seed}",
            "--out", f"runs/observe1_s{seed}_12m",
            "--n_layer", "7", "--n_head", "6", "--n_embd", "384",
            "--block_size", "128", "--batch_size", "128",
            "--steps", str(BASE_STEPS), "--lr", "1e-3", "--warmup", "300",
            "--eval_every", "2000", "--eval_limit", "200",
            "--log_every", "1000", "--save_every", "500",
            "--seed", str(seed), "--device", "cuda", "--resume"]


def arm_cmd(seed: int, curriculum: str, data_dir: str) -> list[str]:
    return [sys.executable, "train/cpt_h4.py",
            "--ckpt", f"runs/observe1_s{seed}_12m/ckpt.pt",
            "--h4", data_dir,
            "--replay", "data/observe1_xfer",
            "--steps", "5000", "--batch_size", "128",
            "--lr", "5e-4", "--warmup", "100", "--replay_frac", "0.75",
            "--eval_every", "500", "--eval_limit", "100",
            "--save_every", "0", "--seed", str(seed),
            "--device", "cuda",
            "--out", f"runs/p2_{curriculum}_cpt_s{seed}"]


def screen(seed: int, log: Path) -> float:
    out = ROOT / "runs" / "p2_screen" / f"base_s{seed}.json"
    if not out.exists():
        sh([sys.executable, "scripts/screen_base_k8.py",
            "--ckpt", f"runs/observe1_s{seed}_12m/ckpt.pt",
            "--observe1", "data/observe1_xfer",
            "--limit", "500", "--batch_size", "64",
            "--out", f"runs/p2_screen/base_s{seed}.json"], log,
           label=f"screen base_s{seed}")
    return json.loads(out.read_text(encoding="utf-8"))["k8_exact"]


def copy_bases_from(base_src: str, seeds: list[int]) -> list[str]:
    """Copy the upstream kernel's base checkpoints into this run's tree."""
    src = Path(base_src)
    copied: list[str] = []
    for seed in seeds:
        dest_dir = ROOT / f"runs/observe1_s{seed}_12m"
        dest = dest_dir / "ckpt.pt"
        if dest.exists():
            print(f"  base s{seed} already present at {dest}", flush=True)
            copied.append(str(dest))
            continue
        hits = sorted(src.glob(f"**/observe1_s{seed}_12m/ckpt.pt"))
        if not hits:
            print(f"  base s{seed}: NOT FOUND under {src}", flush=True)
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(hits[0], dest)
        print(f"  base s{seed}: copied {hits[0]} -> {dest}", flush=True)
        copied.append(str(dest))
    return copied


def find_upstream() -> str | None:
    """Locate the upstream kernel's output tree under /kaggle/input.

    Kaggle mounts a notebook-as-input under /kaggle/input/<slug>/, and the
    slug is not always the ref we asked for, so the tree is DISCOVERED rather
    than assumed. The marker is the gate verdict file the bases stage wrote.
    """
    for root in ("/kaggle/input",):
        p = Path(root)
        if not p.exists():
            continue
        for hit in sorted(p.glob("**/p2_gate.json")):
            print(f"  upstream tree found via {hit}", flush=True)
            return str(hit.parent)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["bases", "arms", "all"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--screen_other", nargs="*", default=[],
                    help="seed:acc pairs screened on the other machine")
    ap.add_argument("--min_valid", type=int, default=2)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--base_src", default=None,
                    help="upstream kernel output holding the base checkpoints")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    log = ROOT / "runs" / "p2_kaggle.log"
    summary: dict = {
        "stage": args.stage,
        "seeds": args.seeds,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gate": None,
        "screens": {},
        "artifacts": {},
        "errors": [],
    }

    try:
        import torch
        n_gpus = torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        n_gpus = 0
    gpus = ([str(i) for i in range(n_gpus)] if args.gpus == "auto"
            else args.gpus.split(","))
    print(f"GPUs visible: {n_gpus} -> {gpus}", flush=True)
    summary["gpus"] = gpus

    gen_shared_data(log)

    if args.stage in ("bases", "all"):
        for seed in args.seeds:
            gen_seed_data(seed, log)

        print("\n== 12.4M bases ==", flush=True)
        cmds = [(base_cmd(s), f"base s{s}") for s in args.seeds]
        rcs = (sh_waves(cmds, log, gpus) if len(gpus) >= 2
               else [sh(c, log, label=lbl) for c, lbl in cmds])
        for seed, rc in zip(args.seeds, rcs):
            if rc != 0:
                summary["errors"].append(f"base s{seed} rc={rc}")

        print("\n== base competence screen ==", flush=True)
        for seed in args.seeds:
            try:
                acc = screen(seed, log)
            except Exception as exc:  # noqa: BLE001
                summary["errors"].append(f"screen s{seed}: {exc}")
                continue
            summary["screens"][str(seed)] = acc
            print(f"  s{seed}: k8 {acc:.4f} -> "
                  f"{'valid' if acc >= BASE_K8_MIN else 'VOID'}", flush=True)

        other = {}
        for item in args.screen_other:
            seed_s, acc_s = item.split(":")
            other[seed_s] = float(acc_s)
        all_screens = {**other, **summary["screens"]}
        n_valid = sum(1 for v in all_screens.values() if v >= BASE_K8_MIN)
        summary["all_screens"] = all_screens
        summary["n_valid"] = n_valid
        verdict = "STOP" if n_valid < args.min_valid else "PASS"
        summary["gate"] = verdict
        gate = {
            "decision": verdict,
            "n_valid": n_valid,
            "min_valid": args.min_valid,
            "threshold": BASE_K8_MIN,
            "all_screens": all_screens,
            "screens_in_this_run": summary["screens"],
            "screens_from_other_machine": other,
            "decided": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": args.stage,
        }
        (ROOT / GATE_FILE).write_text(json.dumps(gate, indent=2), encoding="utf-8")
        print(f"\nGATE {verdict}: {n_valid} valid base(s) "
              f"({all_screens}) -> written to {GATE_FILE}", flush=True)
        if verdict == "STOP":
            print("*** GATE STOP: no CPT arm is trained (P2_PREREG "
                  "stopping_rule). ***", flush=True)

    if args.stage in ("arms", "all"):
        base_src = args.base_src
        if base_src is None:
            base_src = find_upstream()
            if base_src is None:
                print("*** no upstream tree found under /kaggle/input ***",
                      flush=True)
        gate_path = ROOT / GATE_FILE
        if not gate_path.exists() and base_src:
            hits = sorted(Path(base_src).glob("**/p2_gate.json"))
            if not hits:
                hits = sorted(Path(base_src).glob("p2_gate.json"))
            if hits:
                gate_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(hits[0], gate_path)
                print(f"gate file copied from upstream kernel: {hits[0]}",
                      flush=True)
        if not gate_path.exists():
            print(f"*** no gate file at {gate_path}; the arms stage requires the "
                  "bases stage to have decided the gate first ***", flush=True)
            raise SystemExit(2)
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        summary["gate"] = gate.get("decision")
        if gate.get("decision") != "PASS":
            print(f"*** GATE {gate.get('decision')}: no CPT arm is trained ***",
                  flush=True)
            raise SystemExit(3)

        if base_src:
            print(f"\n== base checkpoints from {base_src} ==", flush=True)
            copied = copy_bases_from(base_src, args.seeds)
            summary["copied_bases"] = copied
            if not copied:
                raise SystemExit(4)

        for seed in args.seeds:
            gen_seed_data(seed, log)

        print("\n== CPT arms ==", flush=True)
        valid_seeds = [s for s in args.seeds
                       if gate.get("all_screens", {}).get(str(s), 0) >= BASE_K8_MIN]
        arm_cmds = []
        for seed in valid_seeds:
            arm_cmds.append((arm_cmd(seed, "h4", "data/h4_xfer"), f"h4 arm s{seed}"))
            arm_cmds.append((arm_cmd(seed, "h6", "data/h6_xfer"), f"h6 arm s{seed}"))
        rcs = (sh_waves(arm_cmds, log, gpus) if len(gpus) >= 2
               else [sh(c, log, label=lbl) for c, lbl in arm_cmds])
        for (cmd, lbl), rc in zip(arm_cmds, rcs):
            if rc != 0:
                summary["errors"].append(f"{lbl} rc={rc}")

    for seed in args.seeds:
        base = ROOT / f"runs/observe1_s{seed}_12m/ckpt.pt"
        if base.exists():
            summary["artifacts"][f"base_s{seed}"] = str(base.relative_to(ROOT))
        for curriculum in ("h4", "h6"):
            arm = ROOT / f"runs/p2_{curriculum}_cpt_s{seed}/ckpt.pt"
            if arm.exists():
                summary["artifacts"][f"p2_{curriculum}_cpt_s{seed}"] = str(
                    arm.relative_to(ROOT))

    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = ROOT / (args.out or f"p2_kaggle_summary_{args.stage}.json")
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n== summary ==")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
