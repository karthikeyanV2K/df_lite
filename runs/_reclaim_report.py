"""Enumerate every checkpoint on this disk, hash it, and decide what is
SAFE TO DELETE.

A duplicate is only a duplicate if its BYTES are identical. The MANIFEST's
duplicate list was written from directory names and was wrong for three
entries, so this script measures instead.

This script only REPORTS. The deletion is done by reclaim_disk.py, which
writes a manifest first and re-verifies every deletion after it happens.

Read-only. One-shot.
"""
from __future__ import annotations

import hashlib
import pathlib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]

CANON = {
    "craft": "e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729",
    "base": "55b1755614509ee2fe26a7981d3a6818e9dab5b03ef8e3f970f655c1fb201516",
}
NAMES = {v: k for k, v in CANON.items()}

# The files that MUST survive: the canonical copies P5/P6/P7 read, the four
# P6 arm checkpoints (each the only copy of itself), and the three unique
# checkpoints the old MANIFEST wrongly called duplicates.
KEEP = {
    "kaggle/out_p4_s3_v4/dflite/runs/lm126m_craft/ckpt.pt",
    "kaggle/out_lm44m_s2_probe/dflite/runs/lm44m_s1/ckpt.pt",
    "kaggle/out_p6/dflite/runs/p6/A0/ckpt.pt",
    "kaggle/out_p6/dflite/runs/p6/A1/ckpt.pt",
    "kaggle/out_p6/dflite/runs/p6/A2/ckpt.pt",
    "kaggle/out_p6/dflite/runs/p6/A3/ckpt.pt",
    "kaggle/out_p4_s1_v3/dflite/runs/probe_1gpu/ckpt.pt",
    "kaggle/out_p4_s1_v7/dflite/runs/lm126m_craft/ckpt.pt",
    "kaggle/out_s1/dflite/runs/lm44m_s1/ckpt.pt",
    "kaggle/out_validate/dflite/runs/lm44m_validate/ckpt.pt",
}


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    for p in sorted(ROOT.glob("kaggle/**/*.pt")):
        try:
            h = sha256(p)
        except OSError:
            continue
        rows.append((p.stat().st_size / (1 << 20), h, p.relative_to(ROOT)))
    for p in sorted(ROOT.glob("kaggle/**/ckpt.pt")):
        pass  # already covered by the glob above

    count = Counter(h for _, h, _ in rows)
    print(f"{'MB':>9}  {'sha256 (first 16)':<18} {'copies':>6}  "
          f"{'verdict':<44} path")
    print("-" * 150)
    total = 0.0
    for size, h, rel in sorted(rows, key=lambda r: (-r[0], str(r[2]))):
        n = count[h]
        rs = str(rel).replace("\\", "/")
        if rs in KEEP:
            v = "KEEP (named keeper)"
        elif n > 1:
            v = f"DELETE (identical to {n-1} other copy/copies)"
            total += size
        else:
            v = "KEEP (the only copy of itself)"
        print(f"{size:9.1f}  {h[:16]:<18} {n:>6}  {v:<44} {rs}")
    print()
    print(f"checkpoint reclaimable: {total:,.1f} MB ({total/1024:.2f} GB)")

    # the corpus
    a = ROOT / "kaggle" / "push_p6_corpus" / "pretrain_data" / "train.bin"
    b = ROOT / "kaggle" / "out_data" / "pretrain_data" / "train.bin"
    if a.exists() and b.exists():
        ha, hb = sha256(a), sha256(b)
        mb = a.stat().st_size / (1 << 20)
        print()
        print(f"train.bin  push_p6_corpus {mb:,.1f} MB  sha {ha[:16]}")
        print(f"train.bin  out_data      {b.stat().st_size/(1<<20):,.1f} MB  "
              f"sha {hb[:16]}")
        if ha == hb:
            print(f"  -> IDENTICAL. The push_p6_corpus copy is redundant: "
                  f"{mb:,.1f} MB reclaimable.")
            total += mb
        else:
            print("  -> DIFFERENT. Keep both.")
    print()
    print(f"TOTAL reclaimable: {total:,.1f} MB ({total/1024:.2f} GB)")


if __name__ == "__main__":
    main()
