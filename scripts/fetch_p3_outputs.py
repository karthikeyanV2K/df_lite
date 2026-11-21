"""Fetch both Phase-3 kernel outputs and score the read (P3_PREREG.json A3/A4).

Downloads only the JSON/log artefacts (the 500 MB checkpoints are not needed
for the analysis), verifies every downloaded file against the kernel's own
`artefact_manifest.json`, then runs `scripts/p3_analyze.py`.

Usage:
    python scripts/fetch_p3_outputs.py
    python scripts/fetch_p3_outputs.py --skip-download   # re-verify + re-analyse
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = Path(os.path.expanduser("~/.kaggle"))
JOBS = [
    ("main", "karthikeyanv2k/p3-arms-main", KAGGLE / "access_token",
     ROOT / "kaggle/out_p3_main"),
    ("acc1", "family-acc1/p3-arms-acc1", KAGGLE / "access_token.acc1",
     ROOT / "kaggle/out_p3_acc1"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(ref: str, token_file: Path, dest: Path) -> None:
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = token_file.read_text(encoding="utf-8").strip()
    cmd = [sys.executable, "-m", "kaggle", "kernels", "output", ref,
           "-p", str(dest), "--file-pattern", r"\.(json|log)$"]
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=ROOT, env=env)
    if rc != 0:
        raise SystemExit(f"download failed for {ref} (rc={rc})")


def verify(dest: Path) -> dict:
    manifests = sorted(dest.glob("**/artefact_manifest.json"))
    if not manifests:
        raise SystemExit(f"no artefact_manifest.json under {dest}")
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))["files"]
    base = manifests[0].parent.parent
    checked = failed = missing = 0
    for rel, spec in manifest.items():
        p = base / rel
        if not p.exists():
            missing += 1
            continue
        checked += 1
        got = sha256_file(p)
        if got != spec["sha256"]:
            failed += 1
            print(f"  HASH MISMATCH {rel}: {got[:16]} != {spec['sha256'][:16]}")
    print(f"{dest.name}: {checked} json/log files verified, "
          f"{failed} mismatched, {missing} not downloaded (checkpoints/logs)")
    return {"checked": checked, "failed": failed, "missing": missing}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    results = {}
    for label, ref, token, dest in JOBS:
        if not args.skip_download:
            download(ref, token, dest)
        results[label] = verify(dest)

    cmd = [sys.executable, "scripts/p3_analyze.py",
           "--main_dir", "kaggle/out_p3_main",
           "--acc1_dir", "kaggle/out_p3_acc1",
           "--out", "runs/p3_analysis.json"]
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=ROOT)
    print("manifest check:", results)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
