"""Reclaim the disk space that is REALLY reclaimable, and nothing else.

THE RULES
=========
1. A file may be deleted only if its BYTES survive somewhere else. Identity
   is decided by sha256, never by the directory name.
2. A file may be deleted only if NO kept file depends on its path. The
   paths that scripts and documents name are in KEEP_EXPLICIT.
3. A companion file (an `rng_rank*.pt` next to a checkpoint) may be deleted
   only if its whole directory is being deleted - so a kept checkpoint never
   loses its RNG state.
4. A HARD LINK frees NOTHING when it is deleted. `train.bin` is a hard link
   (stage_p6_corpus.py uses os.link), so the "3.8 GB" the old MANIFEST
   called reclaimable was never reclaimable at all. This script measures
   the link count and reports such files separately.

WHAT IT DOES
============
  --dry-run (the default)   print the plan, change nothing
  --execute                 write the manifest, delete, then VERIFY that
                            every surviving hash group still has a member

The manifest is written BEFORE the deletion, so the record of what was
removed exists even if the process dies half way.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runs" / "disk_reclaim_manifest.json"

# Paths that scripts, documents or the MANIFEST name. These are never
# deleted, even when a byte-identical twin exists.
KEEP_EXPLICIT = {
    # the canonical copies, read by P5/P6/P7 and pinned in MANIFEST.md
    "kaggle/out_p4_s3_v4/dflite/runs/lm126m_craft/ckpt.pt",
    "kaggle/out_lm44m_s2_probe/dflite/runs/lm44m_s1/ckpt.pt",
    # the four P6 arms (each is the only copy of itself)
    "kaggle/out_p6/dflite/runs/p6/A0/ckpt.pt",
    "kaggle/out_p6/dflite/runs/p6/A1/ckpt.pt",
    "kaggle/out_p6/dflite/runs/p6/A2/ckpt.pt",
    "kaggle/out_p6/dflite/runs/p6/A3/ckpt.pt",
    # UNIQUE checkpoints the old MANIFEST wrongly called duplicates
    "kaggle/out_p4_s1_v3/dflite/runs/probe_1gpu/ckpt.pt",
    "kaggle/out_p4_s1_v7/dflite/runs/lm126m_craft/ckpt.pt",
    "kaggle/out_s1/dflite/runs/lm44m_s1/ckpt.pt",
    "kaggle/out_validate/dflite/runs/lm44m_validate/ckpt.pt",
    # named by scripts/hash_p3_inputs.py
    "kaggle/out_s2/dflite/runs/lm44m_s1/ckpt.pt",
    # named by scripts/stage_p2_ckpts_dataset.py
    "kaggle/out_p2_seed31415/dflite/runs/observe1_s31415_12m/ckpt.pt",
    "kaggle/out_p2_seed31415/dflite/runs/p2_h4_cpt_s31415/ckpt.pt",
    "kaggle/out_p2_seed31415/dflite/runs/p2_h6_cpt_s31415/ckpt.pt",
    "kaggle/out_p2_arms/dflite/runs/observe1_s27182_12m/ckpt.pt",
    "kaggle/out_p2_arms/dflite/runs/observe1_s16180_12m/ckpt.pt",
    "kaggle/out_p2_arms/dflite/runs/p2_h4_cpt_s27182/ckpt.pt",
    "kaggle/out_p2_arms/dflite/runs/p2_h6_cpt_s27182/ckpt.pt",
    "kaggle/out_p2_arms/dflite/runs/p2_h4_cpt_s16180/ckpt.pt",
    "kaggle/out_p2_arms/dflite/runs/p2_h6_cpt_s16180/ckpt.pt",
}

# The corpus staging copy. It is a HARD LINK, so deleting it frees nothing;
# it is listed so the plan is complete, and it is reported as 0 bytes.
CORPUS_STAGE = "kaggle/push_p6_corpus/pretrain_data/train.bin"


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan() -> tuple[list[dict], int]:
    """Work out exactly what can go. Returns (deletions, bytes_freed)."""
    files: list[tuple[pathlib.Path, str, int, int]] = []
    for p in sorted(ROOT.glob("kaggle/**/*.pt")):
        try:
            st = p.stat()
            h = sha256(p)
        except OSError:
            continue
        files.append((p, h, st.st_size, st.st_nlink))

    groups: dict[str, list[pathlib.Path]] = {}
    for p, h, _sz, _n in files:
        groups.setdefault(h, []).append(p)

    # every .pt in each directory, for rule 3
    by_dir: dict[pathlib.Path, list[pathlib.Path]] = {}
    for p, _h, _sz, _n in files:
        by_dir.setdefault(p.parent, []).append(p)

    # PASS 1: decide the survivors. A hash group keeps its KEEP_EXPLICIT
    # members; a group with none keeps one member, chosen so that the
    # directory it lives in SURVIVES - a group's survivor is picked from a
    # directory that also holds a keeper, when one exists. (Picking the
    # alphabetically first member instead can strand a whole directory and
    # hold back the big checkpoint that sits next to it.)
    anchored_dirs = {p.parent for p, _h, _s, _n in files
                     if p.relative_to(ROOT).as_posix() in KEEP_EXPLICIT}
    unique_dirs = {p.parent for p, h, _s, _n in files
                   if len(groups[h]) == 1}
    hash_of: dict[pathlib.Path, str] = {}
    survivors: set[pathlib.Path] = set()
    candidates: set[pathlib.Path] = set()
    for h, members in groups.items():
        if len(members) < 2:
            survivors.update(members)          # unique: it stays
            for m in members:
                hash_of[m] = h
            continue
        keep = [p for p in members
                if p.relative_to(ROOT).as_posix() in KEEP_EXPLICIT]
        if not keep:
            anchored = [p for p in members if p.parent in anchored_dirs]
            if not anchored:
                anchored = [p for p in members if p.parent in unique_dirs]
            keep = anchored[:1] if anchored else members[:1]
        survivors.update(keep)
        candidates.update(p for p in members if p not in keep)
        for m in members:
            hash_of[m] = h

    # PASS 2: rule 3. A candidate may go only if EVERY other .pt in its
    # directory is also a candidate - so a kept checkpoint never loses its
    # RNG state and no kept directory is left half-deleted.
    deletions: list[dict] = []
    freed = 0
    for p in sorted(candidates):
        others = [s for s in by_dir[p.parent] if s != p]
        if any(s in survivors for s in others):
            continue                        # a survivor shares this directory
        st = p.stat()
        h = hash_of[p]
        actual = 0 if st.st_nlink > 1 else st.st_size
        twin = [s for s in survivors if hash_of.get(s) == h]
        deletions.append({
            "path": p.relative_to(ROOT).as_posix(),
            "path_obj": p,
            "sha256": h,
            "bytes": st.st_size,
            "nlink": st.st_nlink,
            "frees": actual,
            "kept_twin": (twin[0].relative_to(ROOT).as_posix()
                          if twin else ""),
        })
        freed += actual
    return deletions, freed


_HASH_CACHE: dict[pathlib.Path, str] = {}


def main() -> int:
    execute = "--execute" in sys.argv
    deletions, freed = plan()

    print(f"{'MB':>9} {'nlink':>5}  {'frees':>9}  path")
    print("-" * 140)
    for d in sorted(deletions, key=lambda x: -x["frees"]):
        print(f"{d['bytes']/(1<<20):9.1f} {d['nlink']:>5}  "
              f"{d['frees']/(1<<20):9.1f}  {d['path']}")
    print()
    print(f"{len(deletions)} files, {freed/(1<<20):,.1f} MB "
          f"({freed/(1<<30):.2f} GB) genuinely freed")

    # the corpus staging copy, reported separately
    cs = ROOT / CORPUS_STAGE
    if cs.exists():
        st = cs.stat()
        print()
        print(f"{CORPUS_STAGE}")
        print(f"  size {st.st_size/(1<<20):,.1f} MB, nlink {st.st_nlink} "
              f"-> it is a HARD LINK: deleting it frees "
              f"{0 if st.st_nlink > 1 else st.st_size/(1<<20):,.1f} MB, "
              f"not {st.st_size/(1<<20):,.1f} MB")

    if not execute:
        print()
        print("DRY RUN. Nothing was deleted. Re-run with --execute.")
        return 0

    # the manifest FIRST
    rec = {
        "written": "2026-11-29",
        "rule": "a file is deleted only if a byte-identical (sha256) twin "
                "survives; paths named by scripts or documents are never "
                "deleted; a kept directory is never broken; a hard link "
                "frees nothing and is reported as such",
        "keep_explicit": sorted(KEEP_EXPLICIT),
        "deleted": [{k: v for k, v in d.items() if k != "path_obj"}
                    for d in deletions],
        "bytes_freed": freed,
    }
    MANIFEST.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"\nwrote the manifest {MANIFEST}")

    for d in deletions:
        p = d["path_obj"]
        try:
            p.unlink()
        except OSError as e:
            print(f"  FAILED to delete {d['path']}: {e}")
    print(f"deleted {len(deletions)} files")

    # VERIFY: every hash group must still have a member
    print()
    survivors: dict[str, list[str]] = {}
    for p in sorted(ROOT.glob("kaggle/**/*.pt")):
        try:
            h = sha256(p)
        except OSError:
            continue
        survivors.setdefault(h, []).append(p.relative_to(ROOT).as_posix())
    lost = [d for d in deletions
            if not survivors.get(d["sha256"])]
    if lost:
        print("VERIFICATION FAILED - these hashes have NO surviving copy:")
        for d in lost:
            print(f"  {d['path']}  {d['sha256'][:16]}")
        return 1
    print("VERIFIED: every deleted file's hash still exists elsewhere on disk")
    for d in sorted(deletions, key=lambda x: -x["frees"])[:6]:
        print(f"  {d['sha256'][:16]}  {d['path']}")
        print(f"                kept: {d['kept_twin']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
