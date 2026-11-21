"""
Wait for a Kaggle kernel to finish, then pull its output.

Usage:
  python scripts/kaggle_wait.py --slug karthikeyanv2k/observe-1-arm-c-transfer --out kaggle/out

Polls status, downloads output files on completion, and prints result.json /
ksweep.json if present. Exits non-zero if the kernel errored.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PENDING = ("RUNNING", "QUEUED")


def kaggle(*args: str) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "kaggle", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--interval", type=int, default=240, help="seconds between polls")
    ap.add_argument("--max_hours", type=float, default=3.0)
    args = ap.parse_args()

    deadline = time.time() + args.max_hours * 3600
    polls = 0
    while time.time() < deadline:
        polls += 1
        code, out = kaggle("kernels", "status", args.slug)
        line = next((l for l in out.splitlines() if "status" in l.lower()), out.strip().splitlines()[-1] if out.strip() else "")
        print(f"[poll {polls}] {line.strip()}", flush=True)

        if "COMPLETE" in out.upper() or "ERROR" in out.upper() or "CANCEL" in out.upper():
            break
        time.sleep(args.interval)
    else:
        print("timed out waiting", flush=True)
        sys.exit(2)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\npulling output to {out_dir} ...", flush=True)
    code, out = kaggle("kernels", "output", args.slug, "-p", str(out_dir))
    print(out.strip(), flush=True)

    print("\n" + "=" * 60, flush=True)
    for name in ("result.json", "ksweep.json"):
        hits = list(out_dir.rglob(name))
        for h in hits:
            print(f"\n--- {h.relative_to(out_dir)} ---")
            print(h.read_text(encoding="utf-8"), flush=True)

    metrics = list(out_dir.rglob("metrics.jsonl"))
    if metrics:
        print(f"\n--- {metrics[0].relative_to(out_dir)} (last 6 evals) ---")
        rows = [json.loads(l) for l in metrics[0].read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows[-6:]:
            print(f"  step {r['step']:5d}  val_loss {r['val_loss']:.4f}  val_exact {r['val_exact']:.3f}", flush=True)

    if "ERROR" in out.upper():
        sys.exit(1)


if __name__ == "__main__":
    main()
