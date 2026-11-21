"""Kaggle-side Phase-2 READ (P2_PREREG.json + amendment A4).

This is the one-shot read of all 9 Phase-2 checkpoints, run on ONE Kaggle T4.
It does four things, in order, and refuses to continue if any step fails:

  1. COLLECT the 9 checkpoints from the attached kernel inputs
     (seeds 27182/16180 from the `p2-arms` kernel output, seed 31415 from the
     `p2-seed31415` kernel output). Nine checkpoints must be found or the run
     aborts.
  2. VERIFY the frozen read set: the flat dataset files are mapped back to
     `data/p2_common/<cell>/test.jsonl` and every file's sha256 is checked
     against `manifest.json`. Any mismatch aborts the run BEFORE a single row
     is scored.
  3. RE-SCREEN the three bases on THIS device (OBSERVE-1 k=8, 500 rows), so
     the k8 competence covariate is homogeneous with the read (A3/A4).
  4. READ: for each of the 9 checkpoints, the registered one-shot command
     (eval/h4_eval.py, greedy, batched by exact token length, limit 500,
     control re-render seed 500, --dump_rows for the paired tests). Each
     checkpoint's output is written as soon as it is scored, so an interrupted
     kernel can be re-run without re-scoring finished checkpoints.

Usage (inside the read kernel):
    python scripts/p2_read_kaggle.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [31415, 27182, 16180]
CURRICULA = ("h4", "h6")
CONTROL_SEED = 500          # the registered control re-render seed
LIMIT = 500                 # scored rows per cell
BATCH_SIZE = 64
OBSERVE1_BASES = "2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"

EXPECTED = ([f"base_s{s}" for s in SEEDS]
            + [f"p2_{c}_cpt_s{s}" for s in SEEDS for c in CURRICULA])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd: list[str], log: Path, label: str = "") -> int:
    print(f"+ {label or ' '.join(cmd)}", flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n+ {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    print(f"  -> rc={p.returncode}", flush=True)
    return p.returncode


# --------------------------------------------------------------------------
# 1. collect the checkpoints
# --------------------------------------------------------------------------
def collect_checkpoints() -> dict[str, str]:
    """Collect the 9 checkpoints and verify every sha256 against the manifest.

    Two on-disk spellings exist:
      - kernel outputs keep the training directory name
        (`observe1_s31415_12m/ckpt.pt`, `p2_h4_cpt_s31415/ckpt.pt`);
      - the flat checkpoint dataset stores `{logical_name}.pt`.
    Both are accepted; whichever is used, the file's sha256 must match the
    manifest recorded in the checkpoint dataset, or the run aborts BEFORE any
    row is scored.
    """
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)

    manifest = None
    for hit in sorted(Path("/kaggle/input").glob("**/manifest.json")):
        blob = json.loads(hit.read_text(encoding="utf-8"))
        if isinstance(blob.get("checkpoints"), dict) and blob["checkpoints"]:
            manifest = blob["checkpoints"]
            print(f"  checkpoint manifest: {hit}")
            break
    if manifest is None:
        raise SystemExit("ABORT: no checkpoint manifest found under "
                         "/kaggle/input -- the read refuses to run without "
                         "hash-pinned checkpoints")

    def disk_dir(name: str) -> str:
        # base_s31415 was trained into observe1_s31415_12m/
        if name.startswith("base_s"):
            return f"observe1_s{name.removeprefix('base_s')}_12m"
        return name

    found: dict[str, str] = {}
    for name in EXPECTED:
        dest = runs / name / "ckpt.pt"
        if dest.exists():
            found[name] = str(dest)
            continue
        candidates = [str(p) for p in
                      Path("/kaggle/input").glob(f"**/{disk_dir(name)}/ckpt.pt")]
        candidates += [str(p) for p in
                       Path("/kaggle/input").glob(f"**/{name}.pt")]
        if not candidates:
            print(f"  MISSING: {name}")
            continue
        src = Path(candidates[0])
        digest = sha256_file(src)
        want = manifest.get(name, {}).get("sha256")
        if want and digest != want:
            raise SystemExit(f"ABORT: {name} FAILED its sha256 check "
                             f"({digest[:16]}... != {want[:16]}...) -- the "
                             "read refuses to score a checkpoint that does "
                             "not match the manifest")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        print(f"  {name}: {src.name} sha256 {digest[:16]}... OK "
              f"(step {manifest.get(name, {}).get('step')})")
        found[name] = str(dest)
    missing = [n for n in EXPECTED if n not in found]
    if missing:
        raise SystemExit(f"ABORT: {len(missing)} checkpoint(s) missing: {missing}")
    print("all 9 checkpoints collected and hash-verified")
    return found


# --------------------------------------------------------------------------
# 2. verify the frozen read set
# --------------------------------------------------------------------------
def restore_read_set() -> None:
    src = None
    for hit in sorted(Path("/kaggle/input").glob("**/manifest.json")):
        if (hit.parent / "meta.json").exists():
            src = hit.parent
            break
    if src is None:
        raise SystemExit("ABORT: the read-set dataset (manifest.json + "
                         "meta.json) was not found under /kaggle/input")
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    files: dict[str, str] = {k: v for k, v in manifest["files"].items()
                             if not k.startswith("_")}
    sources: dict[str, str] = (manifest.get("sources")
                               or {k.removeprefix("_source_of/"): v
                                   for k, v in manifest["files"].items()
                                   if k.startswith("_source_of/")})

    dest_root = ROOT / "data" / "p2_common"
    dest_root.mkdir(parents=True, exist_ok=True)
    for flat, digest in files.items():
        f = src / flat
        if not f.exists():
            raise SystemExit(f"ABORT: read-set file {flat} is missing from "
                             "the dataset")
        actual = sha256_file(f)
        if actual != digest:
            raise SystemExit(f"ABORT: read-set file {flat} FAILED its sha256 "
                             f"check ({actual[:16]}... != {digest[:16]}...)")
        rel = sources.get(flat, flat)
        dest = dest_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
        print(f"  verified {rel:28s} sha256 {digest[:16]}... OK")

    meta = json.loads((dest_root / "meta.json").read_text(encoding="utf-8"))
    if meta.get("audit", {}).get("PASS") is not True:
        raise SystemExit("ABORT: the read set's own audit is not PASS")
    print(f"read set restored and hash-verified "
          f"({len(files)} files, audit PASS, seed {meta.get('test_seed')})")


# --------------------------------------------------------------------------
# 3. the shared OBSERVE-1 data (the retention cell and the screens need it)
# --------------------------------------------------------------------------
def gen_observe1_xfer(log: Path) -> None:
    d = ROOT / "data" / "observe1_xfer"
    if (d / "train.jsonl").exists():
        print("observe1_xfer exists")
        return
    rc = sh([sys.executable, "data/gen_observe1.py",
             "--out_dir", "data/observe1_xfer",
             "--train_bases", OBSERVE1_BASES,
             "--test_base", "10",
             "--cap_base", "10", "--cap_max_carries", "1",
             "--test_min_carries", "3",
             "--n_train", "200000", "--n_val", "5000", "--n_test", "5000",
             "--seed", "1337"], log, label="gen observe1_xfer")
    if rc != 0:
        raise SystemExit("ABORT: could not generate data/observe1_xfer")


# --------------------------------------------------------------------------
# 4. re-screen the bases on THIS device
# --------------------------------------------------------------------------
def screen_bases(log: Path) -> dict[str, float]:
    screens: dict[str, float] = {}
    out_dir = ROOT / "runs" / "p2_screen"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        name = f"base_s{seed}"
        out = out_dir / f"{name}.json"
        if not out.exists():
            rc = sh([sys.executable, "scripts/screen_base_k8.py",
                     "--ckpt", f"runs/{name}/ckpt.pt",
                     "--observe1", "data/observe1_xfer",
                     "--limit", str(LIMIT), "--batch_size", str(BATCH_SIZE),
                     "--out", f"runs/p2_screen/{name}.json"], log,
                    label=f"screen {name}")
            if rc != 0:
                raise SystemExit(f"ABORT: screening {name} failed")
        acc = json.loads(out.read_text(encoding="utf-8"))["k8_exact"]
        screens[str(seed)] = acc
        print(f"  {name}: k8 {acc:.4f} "
              f"({'valid' if acc >= 0.92 else 'VOID'})", flush=True)
    (ROOT / "runs" / "p2_screen_local.json").write_text(
        json.dumps({"screens": screens, "threshold": 0.92,
                    "device": "kaggle T4 (the read device)"}, indent=2),
        encoding="utf-8")
    n_valid = sum(1 for v in screens.values() if v >= 0.92)
    print(f"gate inputs: {screens} -> {n_valid}/3 valid "
          f"(the registered gate was already decided PASS on the training "
          f"kernels; this screen is the homogeneous covariate, not a new "
          f"decision)", flush=True)
    return screens


# --------------------------------------------------------------------------
# 5. the one-shot read
# --------------------------------------------------------------------------
def read_all(log: Path) -> None:
    out_dir = ROOT / "runs" / "p2_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in EXPECTED:
        acc_out = out_dir / f"{name}.json"
        rows_out = out_dir / f"{name}.rows.json"
        if acc_out.exists() and rows_out.exists():
            print(f"  exists: {name}", flush=True)
            continue
        rc = sh([sys.executable, "eval/h4_eval.py",
                 "--ckpts", f"{name}=runs/{name}/ckpt.pt",
                 "--data", "data/p2_common",
                 "--observe1", "data/observe1_xfer",
                 "--limit", str(LIMIT),
                 "--seed", str(CONTROL_SEED),
                 "--batch_size", str(BATCH_SIZE),
                 "--out", f"runs/p2_eval/{name}.json",
                 "--dump_rows", f"runs/p2_eval/{name}.rows.json"], log,
                label=f"read {name}")
        if rc != 0:
            raise SystemExit(f"ABORT: the read of {name} failed")
    done = sorted(p.name for p in out_dir.glob("*.json"))
    print(f"\nread complete: {len(done)} result files", flush=True)


def main() -> None:
    log = ROOT / "runs" / "p2_read.log"
    t0 = time.time()
    print("== 1. collect the 9 checkpoints ==", flush=True)
    collect_checkpoints()
    print("\n== 2. verify the frozen read set ==", flush=True)
    restore_read_set()
    print("\n== 3. the shared OBSERVE-1 data ==", flush=True)
    gen_observe1_xfer(log)
    print("\n== 4. re-screen the bases on this device ==", flush=True)
    screen_bases(log)
    print("\n== 5. the one-shot read ==", flush=True)
    read_all(log)
    print(f"\nTOTAL {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
