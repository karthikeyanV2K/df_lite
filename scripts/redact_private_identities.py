#!/usr/bin/env python3
"""Redact third-party identifiers from the PUBLIC copy of this repository.

WHY THIS EXISTS
===============
This project used GPU quota on Kaggle accounts that belong to other people
(family members). Their consent to that use has not been obtained, and their
account names, their private kernel slugs, and the fact that their quota was
used for this research are **not** the owner's to publish. Three of the four
accounts are private; their kernels are not readable by anyone else.

Kaggle usernames are public, but the LINK between a named individual and this
project's use of their quota is not. Publishing the unredacted repository would
publish that link, in a searchable, permanently-archived place, without asking.

THE DESIGN CONSTRAINT THAT SHAPED THIS FILE
===========================================
**This script must not contain the identifiers it removes.** If it did, the
public repository would ship its own de-anonymisation key. So:

  - the identifier -> pseudonym map lives in `_private/redaction_map.json`,
    which is git-ignored and never committed;
  - this file contains only the *pseudonyms*, the *policy*, and the machinery;
  - the map is trivially re-derivable on the owner's own machine from the
    token files (`scripts/kaggle_token_identity.py` asks Kaggle which account
    each `~/.kaggle/access_token.*` belongs to), so **the redaction loses no
    scientific information**. What survives is every fact the experiments
    depend on: how many accounts there were, that they were distinct, their
    quota, and what each one did.

WHAT IS AND IS NOT REDACTED
===========================
  REDACTED    the third-party Kaggle usernames (3 identifiers)
  KEPT        the owner's own account (`karthikeyanv2k`) - it is the repo
              owner and the subject of the whole record
  KEPT        the token FILE NAMES (`access_token.acc1` etc.) - a filename is
              not an identity, and the alias mapping is what makes the
              methodology legible
  KEPT        every scientific fact: four accounts, three distinct, quota
              numbers, kernel slugs *relative to the pseudonym*, all
              preregistered thresholds, seeds, metrics and verdicts

Nothing about a criterion, a threshold, a seed, a data row, a metric or a
verdict is changed. This is a privacy edit, not a scientific edit - see
`REDACTIONS.md` for the auditable list.

USAGE
=====
    python scripts/redact_private_identities.py --check
    python scripts/redact_private_identities.py --apply
    python scripts/redact_private_identities.py --check-history

`--check` reports any tracked file that still contains an identifier and
exits non-zero. `--check-history` does the same across EVERY blob in every
commit, which is the check that matters before publishing: a redaction in the
working tree is worthless if the identifier survives in the history.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_FILE = ROOT / "_private" / "redaction_map.json"

# The pseudonyms this project uses for the third-party accounts. They are
# stable, obviously not real account names, and keep the `accN` alias
# association so the methodology stays readable.
PSEUDONYMS = {"family-acc1", "family-acc3", "family-acc4"}

# The owner's own identifiers. These are KEPT - they are the subject of the
# record and the owner of the repository.
OWNER = "karthikeyanv2k"

# Files that are artefacts of a Kaggle download, not project content.
STRAY = {"dataset-metadata.json"}


def load_map() -> dict[str, str]:
    if not MAP_FILE.exists():
        print(f"MISSING: {MAP_FILE}")
        print("  The map is PRIVATE and is never committed. Recreate it with:")
        print('  {"map": {"<real-account>": "family-acc1", ...}}')
        sys.exit(2)
    data = json.loads(MAP_FILE.read_text(encoding="utf-8"))
    m = data.get("map") if isinstance(data, dict) else None
    if not isinstance(m, dict) or not m:
        print(f"MALFORMED: {MAP_FILE} has no 'map' object")
        sys.exit(2)
    return m


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT,
                         capture_output=True)
    names = [n for n in out.stdout.decode("utf-8", "replace").split("\0") if n]
    return [ROOT / n for n in names]


def is_binary(p: Path) -> bool:
    try:
        chunk = p.read_bytes()[:4096]
    except OSError:
        return True
    return b"\0" in chunk


def scan_text_files(m: dict[str, str]) -> list[tuple[Path, list[str]]]:
    """Tracked text files that still contain an identifier."""
    hits = []
    for p in tracked_files():
        if not p.exists() or is_binary(p):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        found = sorted({k for k in m if k in text})
        if found:
            hits.append((p, found))
    return hits


def scan_history(m: dict[str, str]) -> list[tuple[str, list[str]]]:
    """Every blob in every commit that contains an identifier."""
    hits = []
    revs = subprocess.run(["git", "rev-list", "--all", "--objects"],
                          cwd=ROOT, capture_output=True)
    names: dict[str, str] = {}
    for line in revs.stdout.decode("utf-8", "replace").splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2:
            names[parts[0]] = parts[1]
    seen = set()
    for sha, name in names.items():
        if sha in seen:
            continue
        seen.add(sha)
        blob = subprocess.run(["git", "cat-file", "-p", sha], cwd=ROOT,
                              capture_output=True)
        if blob.returncode != 0:
            continue
        data = blob.stdout
        if b"\0" in data[:4096]:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        found = sorted({k for k in m if k in text})
        if found:
            hits.append((name or sha[:10], found))
    return hits


def apply(m: dict[str, str]) -> int:
    changed = 0
    total = 0
    for p in tracked_files():
        if not p.exists() or is_binary(p):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        new = text
        n = 0
        for real, pseudo in m.items():
            n += new.count(real)
            new = new.replace(real, pseudo)
        if n:
            p.write_text(new, encoding="utf-8", newline="")
            changed += 1
            total += n
            print(f"  redacted {n:3d} x  {p.relative_to(ROOT).as_posix()}")
    print(f"\n{changed} file(s) changed, {total} replacement(s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="rewrite the tracked files in place")
    ap.add_argument("--check", action="store_true",
                    help="fail if any tracked file still contains an identifier")
    ap.add_argument("--check-history", action="store_true",
                    help="fail if any blob in any commit contains one")
    a = ap.parse_args()
    if not (a.apply or a.check or a.check_history):
        a.check = True

    m = load_map()

    if a.apply:
        print("APPLYING the redaction to the tracked files\n")
        apply(m)

    rc = 0
    if a.check:
        hits = scan_text_files(m)
        if hits:
            print(f"FAIL: {len(hits)} tracked file(s) still contain an "
                  f"identifier:")
            for p, found in hits:
                print(f"  {p.relative_to(ROOT).as_posix()}  "
                      f"({len(found)} identifier(s))")
            rc = 1
        else:
            print("PASS: no tracked file contains a third-party identifier")

    if a.check_history:
        hits = scan_history(m)
        if hits:
            print(f"FAIL: {len(hits)} blob(s) in the history contain an "
                  f"identifier:")
            for name, found in hits[:40]:
                print(f"  {name}")
            if len(hits) > 40:
                print(f"  ... and {len(hits) - 40} more")
            rc = 1
        else:
            print("PASS: no blob in the history contains a third-party "
                  "identifier")

    # The owner must never be redacted away - the record is ABOUT that
    # account, and the repository is owned by it.
    if OWNER not in m and OWNER in {p for p in PSEUDONYMS}:
        print("INTERNAL ERROR: the owner's own account was pseudonymised")
        rc = 1

    return rc


if __name__ == "__main__":
    sys.exit(main())
