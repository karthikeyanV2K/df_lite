"""Build the portable handover archive.

One zip file that contains everything the project IS - the code, every
preregistration, every result document, the analysis outputs, the runbooks
and the handover documents - and none of the things it merely CONTAINS (the
3.8 GB corpus and the 1.44 GB checkpoints, which are listed in MANIFEST.md
with their hashes and also live on Kaggle).

The archive is meant to be copied to a cloud drive, emailed to yourself, or
dropped on a USB stick. It is the single file a family member needs.

Usage:
    python scripts/build_handover_archive.py
    python scripts/build_handover_archive.py --out X:/somewhere/else.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# excluded by extension or by directory
EXCLUDE_SUFFIXES = {".pt", ".bin", ".jsonl", ".npy", ".zip", ".pyc"}
EXCLUDE_DIRS = {".git", "__pycache__", ".ipynb_checkpoints",
                # THE PRIVATE REDACTION MAP. It maps third-party identifiers to
                # the pseudonyms used in the public record. The handover
                # archive is distributed by cloud drive and email attachment -
                # putting the de-anonymisation key in it would undo the
                # redaction the moment the archive is shared. It stays on the
                # owner's machine, and it is re-derivable from the token
                # files anyway.
                "_private"}

# The SIDECAR holds the archive's own sha256. It cannot live inside the
# archive: a file cannot contain its own hash. (Building the archive, then
# writing the hash into a document that is inside the archive, changes the
# archive, and therefore the hash - forever.) So the hash goes NEXT TO the
# archive, and the archive carries CHECKSUMS.txt instead, which lists the
# sha256 of every OTHER member. That is enough to detect a corrupted or
# truncated transfer even without the sidecar, and the sidecar is what
# proves the archive itself is the one you sent.
EXCLUDE_NAMES = {"df_lite_handover.zip.sha256"}

# always included, even though some would otherwise be skipped
FORCE_INCLUDE = {
    "kaggle/out_data/pretrain_data/tokenizer.json",
    "kaggle/push_p6/p6_ul.ipynb",
    "kaggle/push_p6/kernel-metadata.json",
}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def wanted(path: Path) -> bool:
    rel = path.relative_to(ROOT).as_posix()
    if rel in FORCE_INCLUDE:
        return True
    if rel in EXCLUDE_NAMES:
        return False
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    if any(part in EXCLUDE_DIRS for part in path.parts):
        return False
    return True


# ------------------------------------------------------------------ the
# LEAK GATE. The handover archive is distributed by cloud drive and email
# attachment. If it contains a third-party identifier, the redaction that
# the public repository performs is undone the moment the archive is
# shared.
#
# This gate is NOT hypothetical. It fired on the first draft of
# REDACTIONS.md, which quoted the identifier -> pseudonym mapping table -
# a redaction record that names what it redacted is not a redaction.
#
# The map is read from the PRIVATE, git-ignored file. The builder is a
# local tool; the map never enters the repository or the archive.
def private_identifiers() -> list[str]:
    p = ROOT / "_private" / "redaction_map.json"
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    m = data.get("map") if isinstance(data, dict) else None
    return sorted(m) if isinstance(m, dict) else []


def assert_no_identifiers(files: list[Path]) -> None:
    """Refuse to build an archive that contains a third-party identifier."""
    ids = private_identifiers()
    if not ids:
        print("NOTE: no private redaction map found - the leak gate could "
              "not run (build continues)")
        return
    bad = []
    for p in files:
        try:
            data = p.read_bytes()
        except OSError:
            continue
        for ident in ids:
            if ident.encode("utf-8") in data:
                bad.append((p.relative_to(ROOT).as_posix(), ident))
    if bad:
        print("LEAK GATE FAILED - the archive would contain "
              f"{len(bad)} third-party identifier(s):")
        for rel, ident in bad[:20]:
            print(f"  {rel}  (identifier #{ids.index(ident)+1})")
        print("  The archive was NOT written. Redact the file first, or "
              "update _private/redaction_map.json.")
        sys.exit(1)
    print(f"leak gate: no third-party identifier in any of the "
          f"{len(files)} members ({len(ids)} identifiers checked)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "df_lite_handover.zip"))
    args = ap.parse_args()
    out = Path(args.out)

    files = [p for p in ROOT.rglob("*")
             if p.is_file() and wanted(p) and not str(p).startswith(str(ROOT / ".git"))]
    total = sum(p.stat().st_size for p in files)

    # THE LEAK GATE RUNS BEFORE THE ARCHIVE IS WRITTEN. A gate that runs
    # after the artefact exists is a report, not a gate.
    assert_no_identifiers(files)

    print(f"archiving {len(files)} files ({total/1e6:.1f} MB uncompressed)")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(ROOT).as_posix())
        # CHECKSUMS.txt is written LAST and covers every OTHER member. It
        # cannot cover itself, for the same reason the sidecar cannot live
        # inside the zip.
        #
        # The ZipInfo is EXPLICIT, because `writestr` with a plain string
        # stamps the CURRENT TIME into the entry - which would make two
        # consecutive builds of identical content produce different
        # archives, and therefore different hashes. A hash that changes
        # every time you rebuild it is a hash nobody can check.
        lines = [f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}"
                 for p in sorted(files)]
        lines.append(
            "# The archive's own sha256 is in the SIDECAR file "
            f"{out.name}.sha256, which sits next to this archive.")
        info = zipfile.ZipInfo("CHECKSUMS.txt", date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        z.writestr(info, "\n".join(lines) + "\n")

    h = hashlib.sha256()
    with out.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()

    # the SIDECAR - the archive's own hash, next to the archive
    side = out.with_name(out.name + ".sha256")
    side.write_text(f"{digest}  {out.name}\n", encoding="utf-8")

    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")
    print(f"sha256 {digest}")
    print(f"wrote {side}")

    # sanity: the archive must contain the things that make it a handover
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
    # The required list is a GATE, so it must itself be checked: a required
    # file that is not in the archive is a failure, and a required file that
    # is not named here is a file nobody knows to look for.
    #
    # The last five entries are the PROOF scripts - the evidence that the
    # failures in PAPER.md §7 were real and that the fixes work. A handover
    # that carries the claims but not the proofs is an assertion, not a
    # record.
    required = ["KNOWLEDGE_TRANSFER.md", "FAMILY_HANDOVER.md", "FAMILY_LETTER.md",
                "MANIFEST.md", "PAPER.md", "README.md", "LICENSE",
                "REDACTIONS.md",
                "P6_PREREG.json", "P6_RUNBOOK.md", "P5_RESULT.md",
                "P4_RESULT.md", "model/gpt.py", "train/pretrain_ul.py",
                "eval/p5_induction.py", "scripts/p6_report.py",
                "scripts/p6_push_check.py", "scripts/p6_push_check_selftest.py",
                "scripts/p6_notebook_compile_check.py",
                "scripts/stage_p6_corpus_output_check.py",
                "scripts/redact_private_identities.py",
                "scripts/set_dataset_visibility.py",
                "scripts/verify_all.py",
                "scripts/p6_withdrawal_banner.py",
                "P7_PREREG.json", "P7_RESULT.md",
                "kaggle/push_p6/p6_ul.ipynb",
                "runs/_validate_mount_discovery.py",
                "runs/_validate_p6_verify_cell.py",
                # P8 - the continuation of the 126M craft model. A handover
                # that carries the registration but not the RUNBOOK (how to
                # start it) or the VERDICT COMPUTER (how to read it) would
                # be a claim without a procedure.
                "P8_PREREG.json", "P8_RUNBOOK.md",
                "scripts/p8_read.py",
                "scripts/build_p8_kaggle_notebook.py",
                "runs/_p8_verdict.py",
                "runs/_p8_verdict_selftest.py",
                "runs/_p8_verify_prereg.py",
                "runs/_p8_validate_launch.py",
                "kaggle/push_p8/p8_continue.ipynb",
                "kaggle/push_p8/kernel-metadata.json",
                "kaggle/push_p8_bundle/p8_run.py"]
    missing = [r for r in required if r not in names]
    if missing:
        print("MISSING FROM THE ARCHIVE:", missing)
        sys.exit(1)
    if "CHECKSUMS.txt" not in names:
        print("MISSING FROM THE ARCHIVE: CHECKSUMS.txt")
        sys.exit(1)

    # the sidecar must name this archive and this archive's hash
    side = out.with_name(out.name + ".sha256")
    if not side.exists():
        print(f"MISSING: the sidecar {side} was not written")
        sys.exit(1)
    side_txt = side.read_text(encoding="utf-8").split()
    if not side_txt or side_txt[0] != digest:
        print(f"SIDECAR MISMATCH: {side} says {side_txt[:1]}, "
              f"the archive hashes to {digest}")
        sys.exit(1)

    # EVERY member listed in CHECKSUMS.txt must actually match - the
    # checksums are verified, not merely written. A CHECKSUMS.txt that is
    # present but wrong is worse than none.
    bad = []
    with zipfile.ZipFile(out) as z:
        body = z.read("CHECKSUMS.txt").decode("utf-8")
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            want, _, name = line.partition("  ")
            if name not in names:
                bad.append(f"{name} (listed but not in the archive)")
                continue
            got = hashlib.sha256(z.read(name)).hexdigest()
            if got != want:
                bad.append(f"{name} (checksum mismatch)")
    if bad:
        print("CHECKSUMS.txt DOES NOT VERIFY:", bad[:5])
        sys.exit(1)

    print(f"archive verified: {len(required)} required files present, "
          f"{len(names) - 1} member checksums verified, sidecar matches")


if __name__ == "__main__":
    main()
