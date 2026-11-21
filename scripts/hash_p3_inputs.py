"""Hash the Phase-3 Kaggle inputs so the relay kernel can prove byte-identity.

The relay copies two private kernel outputs into its own public output. The
copied bytes must be the bytes Phase 2 used, so every input file is pinned by
sha256 here and re-checked inside the relay kernel before it publishes.

Usage:
    python scripts/hash_p3_inputs.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "kaggle/out_data/pretrain_data"
BASE = ROOT / "kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt"
OUT = ROOT / "data/p3_input_hashes.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    files: dict[str, dict] = {}
    for name in ("tokenizer.json", "train.bin", "val.bin", "meta.json"):
        p = CORPUS / name
        if not p.exists():
            raise SystemExit(f"missing corpus file: {p}")
        digest = sha256_file(p)
        files[f"pretrain_data/{name}"] = {"sha256": digest,
                                          "bytes": p.stat().st_size}
        print(f"  pretrain_data/{name:16s} {p.stat().st_size:>13,d}  {digest[:16]}...",
              flush=True)

    digest = sha256_file(BASE)
    files["base/lm44m_s1_ckpt.pt"] = {"sha256": digest,
                                      "bytes": BASE.stat().st_size}
    print(f"  base/lm44m_s1_ckpt.pt     {BASE.stat().st_size:>13,d}  {digest[:16]}...",
          flush=True)

    OUT.write_text(json.dumps({"files": files,
                               "note": "sha256 of every Phase-3 Kaggle input "
                                       "as downloaded from the Phase-2 "
                                       "kernels; the relay kernel verifies "
                                       "these before publishing."},
                              indent=2),
                   encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
