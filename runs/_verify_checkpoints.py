"""Verify every checkpoint on this disk against the CANONICAL hashes, and
report exactly which files are safe to delete.

The MANIFEST's duplicate list was written from directory names and turned
out to be WRONG for three of them: out_p4_s1_v3, out_p4_s1_v7 and out_s1
contain checkpoints with DIFFERENT hashes from the canonical craft
checkpoint and from the canonical base checkpoint. Deleting them on the
strength of the manifest would destroy unique artefacts.

Read-only. One-shot.
"""
import hashlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

CANON = {
    "craft": "e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729",
    "base": "55b1755614509ee2fe26a7981d3a6818e9dab5b03ef8e3f970f655c1fb201516",
}
NAMES = {v: k for k, v in CANON.items()}

# the four P6 arms, which are unique and must be kept
P6_EXPECTED = {
    "6d1d52cc", "5982c080", "5765a33b", "28cf457a",
}


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


rows = []
for p in sorted(ROOT.glob("kaggle/**/ckpt.pt")):
    try:
        h = sha256(p)
    except OSError:
        continue
    size = p.stat().st_size / (1 << 20)
    rel = p.relative_to(ROOT)
    if h in CANON.values():
        verdict = "canonical " + NAMES[h]
    elif h[:8] in P6_EXPECTED:
        verdict = "UNIQUE - a P6 arm checkpoint"
    else:
        verdict = "other"
    rows.append((size, h[:16], str(rel), h, verdict))

# group by hash: a hash that appears more than once has redundant copies
from collections import Counter  # noqa: E402

count = Counter(h for _, _, _, h, _ in rows)
print(f"{'MB':>9}  {'sha256 (first 16)':<18} {'copies':>6}  {'verdict':<38} path")
print("-" * 150)
total_dup = 0.0
for size, h, rel, full, verdict in sorted(rows, key=lambda r: (-r[0], r[2])):
    n = count[full]
    if verdict.startswith("canonical"):
        if n > 1:
            total_dup += size * (n - 1)
            v = f"canonical {NAMES[full]} - {n} copies"
        else:
            v = f"canonical {NAMES[full]} - THE only copy"
    elif verdict.startswith("UNIQUE"):
        if n > 1:
            total_dup += size * (n - 1)
            v = f"other - {n} identical copies"
        else:
            v = "other - THE only copy"
    else:
        v = verdict
    print(f"{size:9.1f}  {h:<18} {n:>6}  {v:<38} {rel}")

print()
print(f"redundant copies (all but one of each identical group): "
      f"{total_dup:,.1f} MB ({total_dup/1024:.2f} GB)")
print()
print("The train.bin duplicate:")
a = ROOT / "kaggle" / "push_p6_corpus" / "pretrain_data" / "train.bin"
b = ROOT / "kaggle" / "out_data" / "pretrain_data" / "train.bin"
if a.exists() and b.exists():
    print(f"  push_p6_corpus {a.stat().st_size/(1<<20):,.1f} MB  "
          f"sha {sha256(a)[:16]}")
    print(f"  out_data      {b.stat().st_size/(1<<20):,.1f} MB  "
          f"sha {sha256(b)[:16]}")
    if sha256(a) == sha256(b):
        print(f"  -> IDENTICAL. The push_p6_corpus copy is redundant: "
              f"{a.stat().st_size/(1<<20):,.1f} MB reclaimable.")
        total_dup += a.stat().st_size / (1 << 20)
print()
print(f"TOTAL reclaimable (checkpoints + train.bin): {total_dup:,.1f} MB "
      f"({total_dup/1024:.2f} GB)")
