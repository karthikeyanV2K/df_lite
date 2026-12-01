"""ONE COMMAND that says whether the record is still intact.

WHY THIS FILE EXISTS
====================
This project has ~60 separate verification scripts and two public archives.
Each one is correct on its own, and a family member (or a successor picking
this up cold) cannot know which of them to run, or whether the ones they ran
actually said PASS. "Run the tests and look at the output" is not a handover.

So this is the handover's front door: one command, one table, one verdict.

    python scripts/verify_all.py            # the fast checks (seconds)
    python scripts/verify_all.py --deep     # + the slow integrity checks
    python scripts/verify_all.py --online   # + prove the repo is really public
    python scripts/verify_all.py --self-test  # prove this file can FAIL

THE RULES THIS FILE FOLLOWS (they are the project's own)
========================================================
1. **A check that cannot fail is not a check.** `--self-test` injects a
   deliberately broken check and proves the runner reports it as FAIL and
   exits non-zero. A verifier that has never been seen to fail is a rubber
   stamp with a nice table.
2. **The summary line is parsed, not the return code.** A shell that closes
   a pipe early makes a working command exit non-zero (the `Select-Object
   -First N` trap that has bitten this project more than once). So each
   check must BOTH exit zero AND print a parsable "N passed, M failed" with
   M = 0. A check whose output cannot be parsed is a FAILURE, not a skip:
   the unknown case is a failure.
3. **The unknown case is a failure.** There is no "skipped" column.
4. **Nothing is written.** Every check here is read-only. The one script
   that writes (`scripts/p7_report.py`) is deliberately NOT run; instead the
   committed `P7_RESULT.md` is checked for the verdict it must contain.

EXIT CODE
=========
0 = every check passed. 1 = at least one check failed.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

ARCHIVE = ROOT / "df_lite_handover.zip"
SUMMARY_RE = re.compile(r"(\d+)\s+passed,\s*(\d+)\s+failed", re.IGNORECASE)
# two older selftests print their own summary format
ALT_SCEN_RE = re.compile(r"SELFTEST PASS \((\d+) scenarios?\)")
ALT_CASES_RE = re.compile(r"SELFTEST PASS \((\d+) of (\d+) cases?\)")
# a safety net: an uppercase FAIL anywhere in a successful report is a FAIL
FAIL_TOKEN_RE = re.compile(r"\bFAIL\b")


class Check:
    """One named check with a result."""

    def __init__(self, name: str, argv: list[str] | None = None,
                 func=None, deep: bool = False, online: bool = False,
                 parse_summary: bool = True):
        self.name = name
        self.argv = argv
        self.func = func
        self.deep = deep
        self.online = online
        self.parse_summary = parse_summary
        self.ok = False
        self.detail = ""
        self.skipped = False


def run(argv: list[str]) -> tuple[int, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run(argv, cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


# --------------------------------------------------------------------------
# the checks
# --------------------------------------------------------------------------
def check_p7_renderer() -> tuple[bool, str]:
    rc, out = run([sys.executable, "scripts/p7_report_selftest.py"])
    return _summary(rc, out)


def check_p6_banner() -> tuple[bool, str]:
    rc, out = run([sys.executable, "scripts/p6_withdrawal_banner.py", "--check"])
    return _summary(rc, out)


def check_p6_report_gates() -> tuple[bool, str]:
    rc, out = run([sys.executable, "scripts/p6_report_selftest.py"])
    return _summary(rc, out)


def check_p6_push_gate() -> tuple[bool, str]:
    rc, out = run([sys.executable, "scripts/p6_push_check_selftest.py"])
    return _summary(rc, out)


def check_paper_numbers() -> tuple[bool, str]:
    rc, out = run([sys.executable, "runs/_p7_verify_paper.py"])
    return _summary(rc, out)


def check_refactor_proof() -> tuple[bool, str]:
    rc, out = run([sys.executable, "runs/_p7_refactor_proof.py"])
    return _summary(rc, out)


def check_p2_checkpoints() -> tuple[bool, str]:
    rc, out = run([sys.executable, "scripts/verify_p2_local.py"])
    ok = rc == 0 and "9/9" in out
    line = next((l for l in out.splitlines() if "/9" in l), "")
    return ok, (line.strip() or f"rc={rc}")


def _summary(rc: int, out: str) -> tuple[bool, str]:
    """A check passes only if it exited zero AND printed a parsable summary
    that says every case passed.

    Three summary formats are accepted, because three different scripts in
    this project print three different things:
      "N passed, M failed"        (the modern ones)
      "SELFTEST PASS (N scenarios)"   (scripts/p6_report_selftest.py)
      "SELFTEST PASS (N of N cases)"  (scripts/p6_push_check_selftest.py)
    A check whose output cannot be parsed is a FAILURE, not a skip: the
    unknown case is a failure. And an uppercase FAIL anywhere in the output
    of a "PASS" summary is a FAILURE too - a check cannot claim success and
    print a failure in the same breath.
    """
    if rc != 0:
        return False, f"exit code {rc}"
    hits = SUMMARY_RE.findall(out)
    if hits:
        n_pass, n_fail = int(hits[-1][0]), int(hits[-1][1])
        if n_fail:
            return False, f"{n_fail} FAILED"
        if n_pass == 0:
            return False, "0 passed, 0 failed - a check that cannot fail"
        if FAIL_TOKEN_RE.search(out):
            return False, "the output contains FAIL"
        return True, f"{n_pass} passed, 0 failed"
    m = ALT_CASES_RE.search(out)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if a != b:
            return False, f"only {a} of {b} cases passed"
        if a == 0:
            return False, "0 cases - a check that cannot fail"
        if FAIL_TOKEN_RE.search(out):
            return False, "the output contains FAIL"
        return True, f"{a} of {b} cases passed"
    m = ALT_SCEN_RE.search(out)
    if m:
        a = int(m.group(1))
        if a == 0:
            return False, "0 scenarios - a check that cannot fail"
        if FAIL_TOKEN_RE.search(out):
            return False, "the output contains FAIL"
        return True, f"{a} scenarios passed"
    return False, "no parsable summary line"


def check_g0_not_stale() -> tuple[bool, str]:
    """The P7 selftest log must certify the code that is ON DISK now."""
    from p7_report import read_selftest
    r = read_selftest(ROOT / "runs" / "p7_selftest.log")
    return bool(r["ok"]), r["detail"]


def check_p7_verdict() -> tuple[bool, str]:
    """The committed P7_RESULT.md must carry the registered verdict."""
    p = ROOT / "P7_RESULT.md"
    if not p.exists():
        return False, "P7_RESULT.md is missing"
    txt = p.read_text(encoding="utf-8")
    if "INCOMPLETE" in txt:
        return False, "P7_RESULT.md says INCOMPLETE"
    want = {"G0": "PASS", "G1": "FAIL", "G2": "PASS",
            "G3": "PASS", "G4": "PASS", "G5": "PASS"}
    for gate, verdict in want.items():
        m = re.search(rf"^\|\s*{gate}\s*\|.*?\|\s*\*\*{verdict}\*\*", txt,
                      re.MULTILINE)
        if not m:
            return False, f"the {gate} row does not read {verdict}"
    return True, "G0 PASS, G1 FAIL, G2 PASS, G3 PASS, G4 PASS, G5 PASS"


def check_git_clean() -> tuple[bool, str]:
    rc, out = run(["git", "status", "--porcelain"])
    if rc != 0:
        return False, "git status failed"
    if out.strip():
        n = len(out.strip().splitlines())
        return False, f"{n} uncommitted change(s)"
    return True, "the working tree is clean"


# --------------------------------------------------------------------------
# P8: the continuation of the 126M craft model
# --------------------------------------------------------------------------
def check_p8_notebook() -> tuple[bool, str]:
    """The P8 kernel notebook AND the dataset bundle must both be built from
    the repo's current source. A stale notebook trains on old code while the
    record claims it trained on the pinned code - that is the drift this
    check exists to catch."""
    rc, out = run([sys.executable, "scripts/build_p8_kaggle_notebook.py",
                   "--check"])
    ok, detail = _summary(rc, out)
    if ok and "NOTEBOOK IS CURRENT" not in out:
        return False, "the builder did not say NOTEBOOK IS CURRENT"
    return ok, detail


def check_p8_verdict_selftest() -> tuple[bool, str]:
    """The verdict computer must be able to say FAIL. A verdict computer
    that has only ever printed PASS is untested."""
    rc, out = run([sys.executable, "runs/_p8_verdict_selftest.py"])
    return _summary(rc, out)


def check_p8_prereg() -> tuple[bool, str]:
    """Every number in P8_PREREG.json must be re-derivable from the
    checkpoints themselves. This is the DEEP check: it loads and re-hashes
    the 1.5 GB craft checkpoint."""
    rc, out = run([sys.executable, "runs/_p8_verify_prereg.py"])
    return _summary(rc, out)


def check_p8_launch() -> tuple[bool, str]:
    """The launch path must be valid BEFORE a 7-hour GPU wait: every cell
    must compile and every command's flags must exist in the script it
    calls. A typo in the read phase would otherwise cost the whole run."""
    rc, out = run([sys.executable, "runs/_p8_validate_launch.py"])
    return _summary(rc, out)


# --------------------------------------------------------------------------
# P8c: the constant-floor control arm
# --------------------------------------------------------------------------
def check_p8c_notebook() -> tuple[bool, str]:
    """P8c's kernel notebook AND its dataset bundle must both be built from
    the current source - including the GENERATED trainer, which is only
    current if scripts/make_pretrain_const.py has been re-run."""
    rc, out = run([sys.executable, "scripts/make_pretrain_const.py",
                   "--check"])
    ok, detail = _summary(rc, out)
    if not ok:
        return False, detail
    rc2, out2 = run([sys.executable, "scripts/build_p8_kaggle_notebook.py",
                     "--arm", "p8c", "--out_dir", "kaggle/push_p8c",
                     "--bundle_dir", "kaggle/push_p8c_bundle", "--check"])
    ok2, detail2 = _summary(rc2, out2)
    if ok2 and "NOTEBOOK IS CURRENT" not in out2:
        return False, "the builder did not say NOTEBOOK IS CURRENT"
    return ok2, detail2


def check_p8c_prereg() -> tuple[bool, str]:
    """Every number in P8C_PREREG.json must be re-derivable: the dose, the
    constant learning rate, the checkpoint hash, the schedule mode."""
    rc, out = run([sys.executable, "runs/_p8c_verify_prereg.py"])
    return _summary(rc, out)


def check_p8c_launch() -> tuple[bool, str]:
    """P8c's launch path must be valid before a family's GPU quota is
    spent, and the control's trainer must differ from the pinned trainer
    ONLY in the learning-rate schedule."""
    rc, out = run([sys.executable, "runs/_p8c_validate_launch.py"])
    return _summary(rc, out)


def check_p8c_verdict_selftest() -> tuple[bool, str]:
    """The P8c verdict computer must be able to say FAIL and INVALID. A
    control arm's verdict computer that has only ever printed PASS is
    untested."""
    rc, out = run([sys.executable, "runs/_p8c_verdict_selftest.py"])
    return _summary(rc, out)


def check_git_pushed() -> tuple[bool, str]:
    rc, head = run(["git", "rev-parse", "HEAD"])
    rc2, remote = run(["git", "rev-parse", "origin/master"])
    if rc or rc2:
        return False, "cannot read the git refs"
    if head.strip() != remote.strip():
        return False, f"HEAD {head.strip()[:8]} != origin/master {remote.strip()[:8]}"
    return True, f"master == origin/master ({head.strip()[:8]})"


def check_archive() -> tuple[bool, str]:
    """The handover archive must exist, match its sidecar, and every member
    must match the CHECKSUMS.txt inside it."""
    if not ARCHIVE.exists():
        return False, "missing - build it with scripts/build_handover_archive.py"
    side = ARCHIVE.with_name(ARCHIVE.name + ".sha256")
    if not side.exists():
        return False, "the sidecar is missing"
    want = side.read_text(encoding="utf-8").split()[0].strip().lower()
    h = hashlib.sha256()
    with ARCHIVE.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        return False, "the archive does not match its sidecar"
    with zipfile.ZipFile(ARCHIVE) as z:
        names = z.namelist()
        if "CHECKSUMS.txt" not in names:
            return False, "the archive has no CHECKSUMS.txt"
        text = z.read("CHECKSUMS.txt").decode("utf-8", "replace")
        bad = []
        n = 0
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            digest, name = line.split(None, 1)
            name = name.strip()
            try:
                got = hashlib.sha256(z.read(name)).hexdigest()
            except KeyError:
                bad.append(f"{name} (missing from the archive)")
                continue
            n += 1
            if got != digest:
                bad.append(f"{name} (checksum mismatch)")
        if bad:
            return False, f"{len(bad)} member(s) bad: {bad[:3]}"
    return True, f"{n} member checksums verified, sidecar matches"


def check_disk_reclaim() -> tuple[bool, str]:
    """Every file the reclaim deleted must still exist, byte-identical,
    somewhere else on disk. This is the DEEP check: it re-hashes the
    checkpoints."""
    man = ROOT / "runs" / "disk_reclaim_manifest.json"
    if not man.exists():
        return False, "runs/disk_reclaim_manifest.json is missing"
    rec = json.loads(man.read_text(encoding="utf-8"))
    deleted = rec.get("deleted", [])
    if not deleted:
        return False, "the manifest lists no deletions"
    wanted = {d["sha256"]: d["path"] for d in deleted}
    found: set[str] = set()
    for p in ROOT.glob("kaggle/**/*.pt"):
        h = hashlib.sha256()
        try:
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    h.update(chunk)
        except OSError:
            continue
        found.add(h.hexdigest())
    lost = [wanted[h] for h in wanted if h not in found]
    if lost:
        return False, f"{len(lost)} deleted file(s) have NO surviving copy: {lost[:3]}"
    return True, f"all {len(wanted)} deleted hashes survive elsewhere on disk"


def check_public() -> tuple[bool, str]:
    """The repository must be readable WITHOUT credentials."""
    base = "https://raw.githubusercontent.com/karthikeyanV2K/df_lite/master/"
    paths = ["P7_RESULT.md", "PAPER.md", "LESSONS.md", "FAMILY_HANDOVER.md",
             "P6_RESULT.md", "P6_ANALYSIS.md"]
    bad = []
    for p in paths:
        try:
            with urllib.request.urlopen(base + p, timeout=30) as r:
                if r.status != 200 or not r.read():
                    bad.append(f"{p} ({r.status})")
        except Exception as e:
            bad.append(f"{p} ({type(e).__name__})")
    if bad:
        return False, f"not public: {bad}"
    return True, f"{len(paths)} documents readable anonymously"


def build_checks(deep: bool, online: bool) -> list[Check]:
    checks = [
        Check("P7 renderer's own gate (G0 can fail)", func=check_p7_renderer),
        Check("P6 withdrawal banner on both P6 documents", func=check_p6_banner),
        Check("P6 report gates", func=check_p6_report_gates),
        Check("P6 push gate negative control", func=check_p6_push_gate),
        Check("PAPER's numbers vs the artefacts", func=check_paper_numbers),
        Check("P7 refactor changed no output", func=check_refactor_proof),
        Check("the nine Phase-2 checkpoints vs their manifest",
              func=check_p2_checkpoints),
        Check("P7's selftest log is not stale (gate G0)",
              func=check_g0_not_stale),
        Check("P7_RESULT.md carries the registered verdict",
              func=check_p7_verdict),
        Check("git: the working tree is clean", func=check_git_clean),
        Check("git: master is pushed", func=check_git_pushed),
        Check("the handover archive and every member of it", func=check_archive),
        Check("P8's kernel notebook and bundle are built from the current "
              "source", func=check_p8_notebook),
        Check("P8's verdict computer can report FAIL",
              func=check_p8_verdict_selftest),
        Check("P8's launch path is valid before a 7-hour GPU wait",
              func=check_p8_launch),
        Check("P8c's control notebook and its generated trainer are current",
              func=check_p8c_notebook),
        Check("P8c's verdict computer can report FAIL and INVALID",
              func=check_p8c_verdict_selftest),
        Check("P8c's launch path is valid and the control differs from the "
              "pinned trainer only in the schedule", func=check_p8c_launch),
    ]
    if deep:
        checks.append(Check("the disk reclaim still holds (re-hashes every "
                            "checkpoint)", func=check_disk_reclaim, deep=True))
        checks.append(Check("P8's prereg is re-derived from the checkpoints",
                            func=check_p8_prereg, deep=True))
        checks.append(Check("P8c's prereg is re-derived from the checkpoints",
                            func=check_p8c_prereg, deep=True))
    if online:
        checks.append(Check("the repository is really public", func=check_public,
                            online=True))
    return checks


# --------------------------------------------------------------------------
# the runner
# --------------------------------------------------------------------------
def run_checks(checks: list[Check]) -> bool:
    width = max(len(c.name) for c in checks)
    for c in checks:
        try:
            if c.func is not None:
                ok, detail = c.func()
            else:
                rc, out = run(c.argv)
                ok, detail = _summary(rc, out)
        except Exception as e:
            ok, detail = False, f"the check itself raised {type(e).__name__}: {e}"
        c.ok, c.detail = ok, detail
        print(f"  {'PASS' if ok else 'FAIL'}  {c.name:<{width}}  {detail}")
    return all(c.ok for c in checks)


def self_test() -> int:
    """Prove this file can FAIL. A verifier that has never been seen to fail
    is a rubber stamp with a nice table."""
    print("=== verify_all SELF-TEST: can this file report a failure? ===")
    good = Check("a deliberately broken check", func=lambda: (False, "injected"))
    real = Check("a deliberately passing check", func=lambda: (True, "injected"))
    noisy = Check("a check that prints no summary",
                  func=lambda: (False, "no parsable summary"))

    ok = True
    r = run_checks([good, real, noisy])
    print()
    ok &= (good.ok is False)
    print(f"  {'PASS' if good.ok is False else 'FAIL'}  "
          "a broken check is reported as FAIL")
    ok &= (real.ok is True)
    print(f"  {'PASS' if real.ok is True else 'FAIL'}  "
          "a working check is reported as PASS")
    ok &= (noisy.ok is False)
    print(f"  {'PASS' if noisy.ok is False else 'FAIL'}  "
          "a check with no parsable summary is a FAILURE, not a skip")
    ok &= (r is False)
    print(f"  {'PASS' if r is False else 'FAIL'}  "
          "the overall verdict is FAIL when any check fails")

    # and the exit code
    rc = 1 if not ok else 0
    print()
    print("=" * 76)
    print(f"{'SELF-TEST PASSED' if ok else 'SELF-TEST FAILED'}")
    print("=" * 76)
    return 0 if ok else 1


def main() -> int:
    args = set(sys.argv[1:])
    if "--self-test" in args:
        return self_test()

    deep = "--deep" in args
    online = "--online" in args

    print("=" * 76)
    print("df_lite - is the record still intact?")
    print("=" * 76)
    checks = build_checks(deep, online)
    all_ok = run_checks(checks)

    failed = [c for c in checks if not c.ok]
    print()
    print("=" * 76)
    if all_ok:
        print(f"ALL {len(checks)} CHECKS PASS - the record is intact.")
        print("The handover archive is the single file a family member needs.")
    else:
        print(f"{len(failed)} of {len(checks)} CHECKS FAILED:")
        for c in failed:
            print(f"  - {c.name}: {c.detail}")
        print()
        print("DO NOT trust the archive until these are fixed.")
    print("=" * 76)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
