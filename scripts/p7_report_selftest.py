"""Selftest for the P7 REPORT RENDERER's gate G0 parser.

WHY THIS EXISTS
===============
Gate G0 decided "the gates G0 have no data" on a run whose selftest had
actually passed 29/29, because the log was written in UTF-16 and the reader
assumed UTF-8. A gate that cannot be shown to FAIL is not known to work.

So this file proves, on synthetic logs built from the REAL current hashes,
that the G0 parser:

  PASSES  a good UTF-8 log
  PASSES  the same good log re-encoded as UTF-16LE with a BOM (the exact
          encoding that broke it)
  FAILS   a log with one failed check
  FAILS   a log with "0 passed, 0 failed" (a check that cannot fail is not
          a check)
  FAILS   a log with no summary line at all
  FAILS   a log whose staleness marker does not match the files on disk
  FAILS   a log with no staleness marker at all
  FAILS   a log that is missing one of the covered files
  FAILS   a log that does not exist

Read-only. One-shot. Exit code 0 = all cases pass.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from p7_report import (  # noqa: E402
    CODE_UNDER_TEST, read_selftest, read_text_any, sha256_file,
)

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def good_log(n_pass: int = 31, n_fail: int = 0,
             hashes: dict | None = None, summary: str | None = None,
             with_marker: bool = True) -> str:
    """Build a synthetic selftest log from the REAL current file hashes."""
    if hashes is None:
        hashes = {rel: sha256_file(ROOT / rel) for rel in CODE_UNDER_TEST}
    lines = ["=" * 76, "T1  a synthetic selftest log", "=" * 76]
    if with_marker:
        for rel, h in hashes.items():
            lines.append(f"CODEHASH {rel} {h}")
    lines += ["", "=" * 76,
              summary if summary is not None else f"{n_pass} passed, "
              f"{n_fail} failed",
              "=" * 76, ""]
    return "\n".join(lines)


def main() -> int:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="p7report_"))
    print(f"scratch: {tmp}")
    print()

    real = {rel: sha256_file(ROOT / rel) for rel in CODE_UNDER_TEST}

    # 1. a good UTF-8 log
    p = tmp / "good_utf8.log"
    p.write_text(good_log(), encoding="utf-8")
    r = read_selftest(p)
    check("a good UTF-8 log PASSES", r["ok"], r["detail"])
    check("  and reports the counts", r["passed"] == 31 and r["failed"] == 0,
          f"passed={r['passed']} failed={r['failed']}")

    # 2. THE SAME LOG IN UTF-16LE WITH A BOM - the encoding that broke it
    p16 = tmp / "good_utf16.log"
    p16.write_bytes(b"\xff\xfe" + good_log().encode("utf-16-le"))
    r = read_selftest(p16)
    check("the SAME good log in UTF-16LE with a BOM PASSES", r["ok"],
          r["detail"])

    # 3. one failed check
    p = tmp / "one_fail.log"
    p.write_text(good_log(n_pass=30, n_fail=1), encoding="utf-8")
    r = read_selftest(p)
    check("a log with one failed check FAILS", not r["ok"], r["detail"])

    # 4. "0 passed, 0 failed" must NOT pass
    p = tmp / "zero_zero.log"
    p.write_text(good_log(n_pass=0, n_fail=0), encoding="utf-8")
    r = read_selftest(p)
    check("'0 passed, 0 failed' FAILS (a check that cannot fail is not a "
          "check)", not r["ok"], r["detail"])

    # 5. no summary line at all
    p = tmp / "no_summary.log"
    p.write_text(good_log(summary="the selftest was interrupted"), encoding="utf-8")
    r = read_selftest(p)
    check("a log with no summary line FAILS", not r["ok"], r["detail"])

    # 6. a STALE marker: one file's hash does not match the file on disk
    tampered = dict(real)
    k = CODE_UNDER_TEST[0]
    tampered[k] = "0" * 64
    p = tmp / "stale.log"
    p.write_text(good_log(hashes=tampered), encoding="utf-8")
    r = read_selftest(p)
    check("a log whose hash does not match the file on disk FAILS",
          not r["ok"], r["detail"])
    check("  and says STALE", "STALE" in r["detail"], r["detail"])
    check("  and names the stale file", k in r["detail"], r["detail"])

    # 7. no staleness marker at all
    p = tmp / "no_marker.log"
    p.write_text(good_log(with_marker=False), encoding="utf-8")
    r = read_selftest(p)
    check("a log with NO staleness marker FAILS", not r["ok"], r["detail"])

    # 8. one covered file missing from the log
    short = {rel: h for rel, h in real.items() if rel != CODE_UNDER_TEST[1]}
    p = tmp / "short.log"
    p.write_text(good_log(hashes=short), encoding="utf-8")
    r = read_selftest(p)
    check("a log missing one covered file FAILS", not r["ok"], r["detail"])
    check("  and names the missing file", CODE_UNDER_TEST[1] in r["detail"],
          r["detail"])

    # 9. no log at all
    r = read_selftest(tmp / "does_not_exist.log")
    check("a missing log FAILS", not r["ok"], r["detail"])

    # 10. read_text_any really is encoding-agnostic
    t = "hello\nworld\n"
    u8 = tmp / "t8.log"
    u8.write_bytes(t.encode("utf-8"))
    u16 = tmp / "t16.log"
    u16.write_bytes(b"\xff\xfe" + t.encode("utf-16-le"))
    check("read_text_any reads UTF-8", read_text_any(u8) == t)
    check("read_text_any reads UTF-16LE with a BOM", read_text_any(u16) == t)

    # 11. and the REAL log in this repo parses without raising
    real_log = ROOT / "runs" / "p7_selftest.log"
    if real_log.exists():
        r = read_selftest(real_log)
        check("the real repo log parses without raising", True,
              f"passed={r['passed']} failed={r['failed']} "
              f"ok={r['ok']}")

    print()
    print("=" * 76)
    print(f"{PASS} passed, {FAIL} failed")
    print("=" * 76)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
