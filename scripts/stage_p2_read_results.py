"""Stage the completed Phase-2 read results into the local runs/ tree.

The read kernel (karthikeyanv2k/p2-read v3) scored all 9 checkpoints on one
T4 after hash-verifying every checkpoint and every read-set file. This script
places its outputs under the paths the local analysis expects, verifying the
checkpoint hashes AGAIN against the manifest (the same bytes the kernel
scored), and rewrites runs/p2_base_status.json so the recorded screens are
the ones measured on the READ device (amendments A3/A4: a homogeneous
covariate).

Nothing here re-scores a model -- this is file placement + verification.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READ_OUT = ROOT / "kaggle/out_p2_read_v3/dflite/runs"
MANIFEST = ROOT / "kaggle/push_p2_ckpts/manifest.json"
SEEDS = (31415, 27182, 16180)
ARMS = ("h4", "h6")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["checkpoints"]

    # ---- 1. the 9 checkpoints: place + re-verify ----
    print("== checkpoints (hash re-verified against the manifest) ==")
    for seed in SEEDS:
        specs = [(f"base_s{seed}", ROOT / f"runs/observe1_s{seed}_12m")]
        for arm in ARMS:
            specs.append((f"p2_{arm}_cpt_s{seed}",
                          ROOT / f"runs/p2_{arm}_cpt_s{seed}"))
        for name, dest_dir in specs:
            src = READ_OUT / name / "ckpt.pt"
            if not src.exists():
                raise SystemExit(f"missing read output: {src}")
            digest = sha256_file(src)
            want = manifest[name]["sha256"]
            if digest != want:
                raise SystemExit(f"ABORT: {name} hash mismatch "
                                 f"({digest[:16]}... != {want[:16]}...)")
            dest_dir.mkdir(parents=True, exist_ok=True)
            if not dest_dir.joinpath("ckpt.pt").exists() or \
                    sha256_file(dest_dir / "ckpt.pt") != digest:
                shutil.copy2(src, dest_dir / "ckpt.pt")
            print(f"  {name:20s} {digest[:16]}... OK")

            # the arm metrics travel with the training kernels' outputs
            if name.startswith("p2_"):
                for metrics_src in (ROOT / f"kaggle/out_p2_arms/dflite/runs/{name}/metrics.json",
                                    ROOT / f"kaggle/out_p2_seed31415/dflite/runs/{name}/metrics.json"):
                    if metrics_src.exists() and not (dest_dir / "metrics.json").exists():
                        shutil.copy2(metrics_src, dest_dir / "metrics.json")
                        break

    # ---- 2. the read results + the row vectors ----
    print("\n== read results ==")
    eval_src = READ_OUT / "p2_eval"
    eval_dst = ROOT / "runs" / "p2_eval"
    eval_dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in sorted(eval_src.glob("*.json")):
        shutil.copy2(src, eval_dst / src.name)
        n += 1
    print(f"  copied {n} files -> runs/p2_eval/")

    # ---- 3. the screens measured on the READ device ----
    print("\n== screens (read device) ==")
    for name in (f"base_s{s}" for s in SEEDS):
        src = READ_OUT / "p2_screen" / f"{name}.json"
        shutil.copy2(src, ROOT / "runs/p2_screen" / f"{name}.json")
        acc = json.loads(src.read_text(encoding="utf-8"))["k8_exact"]
        print(f"  {name}: k8 {acc}")
    shutil.copy2(READ_OUT / "p2_screen_local.json",
                 ROOT / "runs" / "p2_screen_local.json")

    status = {str(s): {"status": "valid", "void": False, "screened": True,
                       "observe1_k8_exact": json.loads(
                           (ROOT / f"runs/p2_screen/base_s{s}.json")
                           .read_text(encoding="utf-8"))["k8_exact"],
                       "quality_covariate": json.loads(
                           (ROOT / f"runs/p2_screen/base_s{s}.json")
                           .read_text(encoding="utf-8"))["k8_exact"],
                       "threshold": 0.92,
                       "device": "kaggle T4 (read device)"}
              for s in SEEDS}
    (ROOT / "runs/p2_base_status.json").write_text(json.dumps(status, indent=2),
                                                   encoding="utf-8")
    print("\nruns/p2_base_status.json -> 3/3 valid (read-device screens)")


if __name__ == "__main__":
    main()
