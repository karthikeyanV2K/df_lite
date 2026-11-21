"""Verify the local runs/ tree against the Phase-2 checkpoint manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    man = json.loads((ROOT / "kaggle/push_p2_ckpts/manifest.json")
                     .read_text(encoding="utf-8"))["checkpoints"]

    def local_path(name: str) -> Path:
        # base_s<seed> was trained into observe1_s<seed>_12m/
        if name.startswith("base_s"):
            seed = name.removeprefix("base_s")
            return ROOT / f"runs/observe1_s{seed}_12m/ckpt.pt"
        return ROOT / f"runs/{name}/ckpt.pt"

    ok = 0
    for name, meta in man.items():
        local = local_path(name)
        if not local.exists():
            print(f"  {name:22s} MISSING locally")
            continue
        d = sha256_file(local)
        if d != meta["sha256"]:
            print(f"  {name:22s} MISMATCH  local {d[:16]}...  "
                  f"manifest {meta['sha256'][:16]}...")
        else:
            ok += 1
            print(f"  {name:22s} ok")
    print(f"\n{ok}/9 local checkpoints byte-identical to the read")


if __name__ == "__main__":
    main()
