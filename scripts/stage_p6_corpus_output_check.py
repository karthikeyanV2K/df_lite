"""NEGATIVE CONTROL for scripts/stage_p6_corpus.py's output reporting.

THE BUG
-------
The upload script printed `out.strip()[-800:]` - the LAST 800 characters of
the Kaggle CLI's output. The Kaggle CLI prints its human messages FIRST
and its progress bar LAST, so the slice showed ONLY the progress bar and
HID the one line that says whether the upload was accepted.

That is how TWO failed 3 GB uploads looked exactly like a successful one:
the progress bar said "100% 2.92G/2.92G" and the message that said
"Dataset creation error: ... already in use by a notebook" was nowhere in
the output.

The CLI also exits rc=0 while PRINTING AN ERROR, so the exit code alone
is not proof either.

WHAT THIS DOES
--------------
It feeds the reporter the REAL captured outputs - the successful one and
the two failures - and checks that:
  * the human message is VISIBLE
  * a failure is reported as a failure even when rc == 0
  * a success is reported as a success

    python scripts/stage_p6_corpus_output_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import stage_p6_corpus as S                                # noqa: E402

FAILS: list[str] = []

# ---- the REAL captured outputs -------------------------------------------
#
# The progress bar is reproduced with MANY lines, because that is what
# actually hid the message: the CLI refreshes the bar continuously, so the
# last 800 characters of a real 3 GB upload were ALL progress bar.
_BAR = "".join(
    f"  {p:3d}%|{'#' * 20}| {p/100:.2f}G/2.92G [03:54<00:00, 13.0MB/s]\n"
    for p in range(0, 101, 2))

SUCCESS = (
    "Starting upload for file pretrain_data.zip\n"
    "Upload successful: pretrain_data.zip (2.92G)\n"
    "Your private Dataset is being created. Please check progress at "
    "https://www.kaggle.com/datasets/karthikeyanv2k/p6-lm44m-pretrain-data\n"
    + _BAR
)

FAIL_TITLE = (
    "Starting upload for file pretrain_data.zip\n"
    "Upload successful: pretrain_data.zip (2.92G)\n"
    'Dataset creation error: The requested title "P6 44M pretrain corpus" '
    "is already in use by a notebook. Please choose another title.\n"
    + _BAR
)

FAIL_SLUG = (
    "Starting upload for file pretrain_data.zip\n"
    "Upload successful: pretrain_data.zip (2.92G)\n"
    'Dataset creation error: The requested title "lm44m pretrain data 4GB" '
    "is already in use by a notebook. Please choose another title.\n"
    + _BAR
)


def check(name: str, out: str, rc: int, want_ok: bool, must_show: str) -> None:
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        got = S.report_cli_output(out, rc)
    text = buf.getvalue()
    if got is want_ok:
        print(f"  PASS  {name}: reported ok={got}")
    else:
        FAILS.append(name)
        print(f"  FAIL  {name}: reported ok={got}, expected {want_ok}")
    if must_show in text:
        print(f"  PASS  {name}: the message is VISIBLE in the output")
    else:
        FAILS.append(name + " (message hidden)")
        print(f"  FAIL  {name}: the message is HIDDEN - the old "
              f"`out.strip()[-800:]` bug")
    print()


print("=" * 72)
print("1. a SUCCESSFUL upload")
print("=" * 72)
check("success", SUCCESS, 0, True, "Your private Dataset is being created")

print("=" * 72)
print("2. the FIRST failure - a TITLE collision, rc=0")
print("=" * 72)
check("title collision", FAIL_TITLE, 0, False,
      "already in use by a notebook")

print("=" * 72)
print("3. the SECOND failure - the SAME error with a DIFFERENT title")
print("=" * 72)
check("slug collision", FAIL_SLUG, 0, False,
      "already in use by a notebook")

print("=" * 72)
print("4. the old behaviour, for the record")
print("=" * 72)
old_slice = FAIL_TITLE.strip()[-800:]
if "already in use by a notebook" in old_slice:
    print("  the old slice WOULD have shown the message here")
else:
    print("  the old slice `out.strip()[-800:]` SHOWED ONLY THE PROGRESS BAR:")
    for ln in old_slice.splitlines()[-3:]:
        print(f"    {ln}")
    print("  -> the one line that said the upload FAILED was invisible.")

print()
print("=" * 72)
if FAILS:
    print(f"FAILED: {len(FAILS)} check(s)")
    for f in FAILS:
        print(f"  - {f}")
    sys.exit(1)
print("PASS - the CLI's verdict is visible, and a failure is a failure")
