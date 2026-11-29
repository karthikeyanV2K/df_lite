"""Add and verify the P7 WITHDRAWAL BANNER on the two P6 documents.

WHY THIS EXISTS
===============
`P6_RESULT.md` and `P6_ANALYSIS.md` state P6's central verdict - "the loop
and the copy are the same circuit at this scale" - **verbatim**. P7 withdrew
that inference. `PAPER.md` and `LESSONS.md` already carry the withdrawal,
but a reader who opens either P6 document *on its own* - and both are public,
standalone, and linked from the README - would read the withdrawn claim with
no correction next to it.

This is the same defect class the project has hit many times: **the record
that survives is not the record that was updated.** The fix is not to rewrite
P6 (a later experiment must not silently edit an earlier one). The fix is to
put the correction ON the document, visibly, without touching what the
document actually says.

THE THREE RULES
===============
1. **The banner is the only addition.** Everything below it in
   `P6_RESULT.md` must stay **byte-identical** to what
   `scripts/p6_report.py` produces. That generator is sha-pinned
   (79744ac7...) and is NOT modified by this script - it is only RUN.
2. **The correction is verified against the real artefact.** The numbers in
   the banner are READ FROM `runs/p7/p7_results.json` and
   `runs/p7/circuit.json`, not typed in. If an artefact changes, this script
   fails and demands a human look.
3. **Staleness is detectable.** The sha256 of each document's body (the
   marker blocks removed) is written to `runs/p6_withdrawal_manifest.json`.
   `--check` compares the body on disk with that hash, so an edit to the
   body - by a human or by a regeneration - is DETECTED, not absorbed.

THE MARKER MECHANISM
====================
A marker block is a run of whole lines:

    <!-- P7-WITHDRAWAL-BANNER:BEGIN -->
    ...visible markdown...
    <!-- P7-WITHDRAWAL-BANNER:END -->

The HTML comments are invisible when the file is rendered, so the correction
is visible but the machinery is not. There are two insertion modes, and
`strip_markers` reverses each of them EXACTLY:

  BANNER  the block REPLACES one blank line (the one after the H1). Stripping
          restores that blank line.
  INLINE  the block is INSERTED BEFORE a known line, and carries a trailing
          blank line of its own. Stripping removes the block and that blank.

Both modes are byte-exactly reversible, which is what lets the check below
be a byte-for-byte comparison rather than a fuzzy one.

Usage:
    python scripts/p6_withdrawal_banner.py --apply     # inject + bless
    python scripts/p6_withdrawal_banner.py --check     # verify only
    python scripts/p6_withdrawal_banner.py              # == --check

Exit code 0 = everything checks out.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

RESULTS = ROOT / "P6_RESULT.md"
ANALYSIS = ROOT / "P6_ANALYSIS.md"
MANIFEST = ROOT / "runs" / "p6_withdrawal_manifest.json"
PREREG = ROOT / "runs" / "p7" / "p7_results.json"
CIRCUIT = ROOT / "runs" / "p7" / "circuit.json"
GENERATOR = ROOT / "scripts" / "p6_report.py"
GENERATOR_SHA = "79744ac7d2353392d573f31a4116999f8e560145a09cd7d21018309e89275bc1"

BANNER_BEGIN = "<!-- P7-WITHDRAWAL-BANNER:BEGIN -->"
BANNER_END = "<!-- P7-WITHDRAWAL-BANNER:END -->"
INLINE_BEGIN = "<!-- P7-WITHDRAWAL-INLINE:BEGIN -->"
INLINE_END = "<!-- P7-WITHDRAWAL-INLINE:END -->"

BEGIN_RE = re.compile(r"^[ \t]*<!-- P7-WITHDRAWAL-(BANNER|INLINE):BEGIN -->\s*$")
END_RE = re.compile(r"^[ \t]*<!-- P7-WITHDRAWAL-(BANNER|INLINE):END -->\s*$")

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


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def mn(x: float) -> str:
    """Format a signed number with a typographic minus (U+2212), so the
    banner does not mix '-' and '-' in the same sentence."""
    return f"{x:+.3f}".replace("-", "−")


# --------------------------------------------------------------------------
# the marker mechanics - exactly reversible in both directions
# --------------------------------------------------------------------------
def strip_markers(text: str) -> str:
    """Remove every marker block, restoring the document byte-for-byte."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        m = BEGIN_RE.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        kind = m.group(1)
        j = i + 1
        while j < len(lines) and not END_RE.match(lines[j]):
            if BEGIN_RE.match(lines[j]):
                raise ValueError("nested marker block")
            j += 1
        if j >= len(lines):
            raise ValueError(f"unterminated {kind} marker block")
        if kind == "BANNER":
            # the block REPLACED a blank line: put it back
            out.append("")
        # both kinds end with a blank line of their own: drop it
        i = j + 1
        if i < len(lines) and lines[i].strip() == "":
            i += 1
    return "\n".join(out)


def _block(begin: str, body: list[str], end: str, indent: str = "") -> list[str]:
    lines = [indent + begin, ""]
    lines += [indent + l if l else "" for l in body]
    lines += [indent + end, ""]
    return lines


def replace_blank_after(text: str, anchor: str, block: list[str]) -> str:
    """Replace the blank line that follows the paragraph starting with
    `anchor` with `block` (which ends with a blank line of its own)."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if anchor in line:
            j = i
            while j + 1 < len(lines) and lines[j + 1][:1] in (" ", "\t"):
                j += 1
            if j + 1 >= len(lines) or lines[j + 1].strip() != "":
                raise ValueError(f"no blank line follows {anchor[:50]!r}")
            return "\n".join(lines[: j + 1] + block + lines[j + 2:])
    raise ValueError(f"anchor not found: {anchor[:50]!r}")


def insert_before(text: str, line_anchor: str, block: list[str]) -> str:
    """Insert `block` immediately before the line that starts with
    `line_anchor`. `block` carries its own trailing blank line."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.startswith(line_anchor):
            return "\n".join(lines[:i] + block + lines[i:])
    raise ValueError(f"line not found: {line_anchor[:50]!r}")


# --------------------------------------------------------------------------
# the facts the banner quotes - READ FROM THE ARTEFACTS, never typed
# --------------------------------------------------------------------------
def read_facts() -> dict:
    res = json.loads(PREREG.read_text(encoding="utf-8"))
    cir = json.loads(CIRCUIT.read_text(encoding="utf-8"))

    comp = res["comparisons"]["C1b"]["copy8_delta"]
    top3 = cir["sets"]["top3"]
    ctl = res.get("g5", {}).get("control_explicit", {})
    t3 = res.get("g5", {}).get("sets", {}).get("top3", {})

    facts = {
        "copy8_delta": comp["delta"],
        "ci_lo": comp["ci_lo"],
        "ci_hi": comp["ci_hi"],
        "gain_reduction": top3["gain_reduction"],
        "p_target_control": ctl.get("p_target_mean"),
        "p_target_top3": t3.get("p_target_mean"),
    }
    # the numbers the banner asserts, as the assertions themselves.
    # NOTE: `gain_reduction` is stored as a POSITIVE fraction (0.7111 means
    # "the gain fell BY 71.1%"); the banner prints it with the minus sign
    # that reads correctly in a sentence.
    assert abs(facts["copy8_delta"] - (-0.039)) < 5e-4, facts
    assert abs(facts["ci_lo"] - (-0.176)) < 5e-4, facts
    assert abs(facts["ci_hi"] - 0.092) < 5e-4, facts
    assert abs(facts["gain_reduction"] - 0.711) < 5e-3, facts
    assert abs(facts["p_target_control"] - 0.836) < 5e-4, facts
    assert abs(facts["p_target_top3"] - 0.427) < 5e-4, facts
    return facts


def _headline(facts: dict, extra_clause: str = "") -> list[str]:
    return [
        "> #### ⚠ THE CENTRAL VERDICT IN THIS DOCUMENT IS **WITHDRAWN** "
        "(2026-11-29, by P7)",
        ">",
        "> The sentence **\"the loop and the copy are the same circuit at this "
        f"scale\"**{extra_clause} is **not supported.** P7 took the decode-time "
        "route this verdict itself named, and found that removing the copy "
        "circuit does **not** break the repetition loop: the circuit was "
        f"demonstrably gone (top-3 ablation gain "
        f"**−{facts['gain_reduction']:.1%}**, exactly P5's registered C3; "
        "p(target) at copy positions "
        f"{facts['p_target_control']:.3f} → {facts['p_target_top3']:.3f}) and "
        "the loop survived (copy8 "
        f"**{mn(facts['copy8_delta'])}**, 95% CI "
        f"[{mn(facts['ci_lo'])}, {mn(facts['ci_hi'])}]).",
        ">",
        "> **Every measurement in this document stands. Only the causal "
        "inference drawn from them is withdrawn.** The corrected statement is: "
        "*the repetition is a generic argmax attractor, and the induction "
        "circuit is one route into it, not the mechanism of it.*",
        ">",
        "> **Where the correction is written out:** `P7_RESULT.md` (the "
        "verdict), `PAPER.md` §5.5 (the correction), `P7_PREREG.json` (the "
        "interpretation table that required it), `LESSONS.md` §0 and §6.5.",
    ]


def banner_results(facts: dict) -> list[str]:
    body = _headline(facts) + [
        ">",
        "> The text below is preserved **exactly as generated** by "
        f"`scripts/p6_report.py` (sha256 `{GENERATOR_SHA[:8]}…`), because an "
        "honest reading that was later corrected is worth keeping, and "
        "because changing it would hide how the error was made. "
        "`scripts/p6_withdrawal_banner.py --check` verifies that this banner "
        "is the only hand-added content and that everything below is "
        "byte-identical to the generator's output.",
    ]
    return _block(BANNER_BEGIN, body, BANNER_END)


def inline_results(facts: dict) -> list[str]:
    body = [
        "> ⚠ **WITHDRAWN by P7 (2026-11-29).** The inference — *\"the loop and "
        "the copy are the same circuit at this scale\"* — **is not "
        "supported.** Every measurement in this sentence stands; only the "
        "causal claim is withdrawn. Removing the circuit at decode time did "
        f"**not** break the loop (copy8 {mn(facts['copy8_delta'])}, CI "
        f"[{mn(facts['ci_lo'])}, {mn(facts['ci_hi'])}]) while the circuit "
        f"was demonstrably gone (−{facts['gain_reduction']:.1%} gain "
        "reduction). The repetition is a generic argmax attractor; the "
        "induction circuit is one route into it, not the mechanism of it. "
        "See `P7_RESULT.md`.",
    ]
    return _block(INLINE_BEGIN, body, INLINE_END)


def banner_analysis(facts: dict) -> list[str]:
    body = _headline(facts,
                     " — and the numbered item that repeats it in §5 —") + [
        ">",
        "> **What survives:** every measurement, every gate verdict, and the "
        "practical answer this document reached — *the decoding fix is the "
        "answer* — which P7 **reinforced** (decode-time circuit intervention "
        "copy8 −0.193; the trivial `no_repeat_4gram` decoder −0.742).",
        ">",
        "> **What was wrong:** the *causal inference*. The penalty broke the "
        "loop and destroyed the circuit **together**, and P6 read that "
        "conjunction as identity. P7 separated them, and they are not the "
        "same thing.",
        ">",
        "> This file is hand-written and is otherwise **unchanged**: the "
        "diagnosis, the bias directions, and the statements of what the run "
        "cannot support all stand. "
        "`scripts/p6_withdrawal_banner.py --check` verifies that this banner "
        "is the only addition and that the body is unchanged since it was "
        "blessed.",
    ]
    # the analysis banner also names the numbered item in section 5
    return _block(BANNER_BEGIN, body, BANNER_END)


def inline_analysis_verdict(facts: dict) -> list[str]:
    body = [
        "> ⚠ **WITHDRAWN by P7 (2026-11-29).** The last clause — *\"the loop "
        "and the copy are the same circuit at this scale\"* — **is not "
        "supported.** Every measurement in this line stands; only that causal "
        "inference is withdrawn. See the banner at the top of this file and "
        "`P7_RESULT.md`.",
    ]
    return _block(INLINE_BEGIN, body, INLINE_END)


def inline_analysis_item3(facts: dict) -> list[str]:
    body = [
        "> ⚠ **WITHDRAWN by P7 (2026-11-29).** The inference — *\"same "
        "circuit\"* — **is not supported.** The measurements above stand. "
        "Removing the circuit at decode time did **not** break the loop "
        f"(copy8 {mn(facts['copy8_delta'])}, CI "
        f"[{mn(facts['ci_lo'])}, {mn(facts['ci_hi'])}]) while the circuit "
        f"was demonstrably gone (−{facts['gain_reduction']:.1%} gain "
        "reduction). The repetition is a generic argmax attractor; the "
        "induction circuit is one route into it, not the mechanism of it. "
        "See `P7_RESULT.md`.",
    ]
    # INDENTED, so the marker stays INSIDE its numbered list item.
    return _block(INLINE_BEGIN, body, INLINE_END, indent="   ")


def canonical_results_body() -> str:
    """Run the PINNED generator into a scratch file and return its output.

    `scripts/p6_report.py` is sha-pinned by amendment A3 and is NOT
    modified here. It is only RUN, into a scratch path, so that the body of
    P6_RESULT.md can be compared with what the generator produces TODAY.
    """
    probe = ROOT / "runs" / "_p6_canonical_probe.md"
    if probe.exists():
        probe.unlink()
    subprocess.run(
        [sys.executable, str(GENERATOR),
         "--runs", "kaggle/out_p6/dflite/runs/p6", "--out",
         str(probe.relative_to(ROOT))],
        cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    body = probe.read_text(encoding="utf-8")
    probe.unlink()
    return body


def main() -> int:
    apply = "--apply" in sys.argv
    facts = read_facts()
    print("the facts the banner quotes, read from the artefacts:")
    print(f"  copy8 delta C1b   {facts['copy8_delta']:+.4f} "
          f"[{facts['ci_lo']:+.4f}, {facts['ci_hi']:+.4f}]")
    print(f"  top-3 gain reduct {-facts['gain_reduction']:.4%}")
    print(f"  p(target)          {facts['p_target_control']:.4f} -> "
          f"{facts['p_target_top3']:.4f}")
    print()

    # the generator must still be the pinned one
    gen_sha = hashlib.sha256(GENERATOR.read_bytes()).hexdigest()
    check("scripts/p6_report.py is still the sha-pinned generator",
          gen_sha == GENERATOR_SHA, gen_sha[:16])

    canonical = canonical_results_body()
    res_text = RESULTS.read_text(encoding="utf-8")
    ana_text = ANALYSIS.read_text(encoding="utf-8")

    # the anchors must still be where we expect them
    anchor_res = "**The loop and the copy are the same circuit at this scale**"
    check("the P6_RESULT.md anchor sentence is still present",
          anchor_res in canonical)

    if apply:
        # ---- P6_RESULT.md: banner replaces the blank after the H1; the
        # inline marker is inserted before "Arms whose copy8 fell..."
        r_body = strip_markers(res_text)
        r_new = replace_blank_after(r_body, "# P6 - training-side",
                                    banner_results(facts))
        r_new = insert_before(r_new,
                               "Arms whose copy8 fell significantly",
                               inline_results(facts))

        # ---- P6_ANALYSIS.md: banner replaces the blank after the H1; the
        # verdict-line marker is inserted before "Cost: 4 arms"; the
        # section-5 marker is inserted before item 4, indented so that it
        # stays inside item 3.
        a_body = strip_markers(ana_text)
        a_new = replace_blank_after(a_body, "# P6 - training-side",
                                    banner_analysis(facts))
        a_new = insert_before(a_new, "Cost: 4 arms",
                               inline_analysis_verdict(facts))
        a_new = insert_before(a_new, "4. **The penalty is not free.**",
                               inline_analysis_item3(facts))

        RESULTS.write_text(r_new, encoding="utf-8")
        ANALYSIS.write_text(a_new, encoding="utf-8")
        man = {
            "written": "2026-11-29",
            "rule": "the P7 withdrawal banner is the ONLY hand-added content "
                    "in these two documents; P6_RESULT.md's body must stay "
                    "byte-identical to what scripts/p6_report.py produces, "
                    "and P6_ANALYSIS.md's body must match the blessed hash",
            "files": {
                "P6_RESULT.md": {
                    "body_sha256": sha256_text(strip_markers(r_new)),
                    "source": "scripts/p6_report.py",
                    "generator_sha256": gen_sha,
                },
                "P6_ANALYSIS.md": {
                    "body_sha256": sha256_text(strip_markers(a_new)),
                    "source": "hand-written (no generator)",
                },
            },
        }
        MANIFEST.write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(f"\napplied; wrote {MANIFEST.name}")
        res_text = r_new
        ana_text = a_new

    print()
    print("=== P6_RESULT.md ===")
    r_body = strip_markers(res_text)
    check("the body is byte-identical to the generator's output TODAY",
          r_body == canonical,
          f"body sha {sha256_text(r_body)[:16]} vs canonical "
          f"{sha256_text(canonical)[:16]}")
    check("the banner is present exactly once",
          res_text.count(BANNER_BEGIN) == 1)
    check("the inline marker is present exactly once",
          res_text.count(INLINE_BEGIN) == 1)
    check("the withdrawal banner is ABOVE the conclusion",
          res_text.find(BANNER_BEGIN) < res_text.find("## Conclusion"))
    check("the inline marker is INSIDE the conclusion",
          res_text.find(INLINE_BEGIN) > res_text.find("## Conclusion"))
    check("no marker text leaked into the body",
          "P7-WITHDRAWAL" not in r_body)

    print()
    print("=== P6_ANALYSIS.md ===")
    a_body = strip_markers(ana_text)
    check("the banner is present exactly once",
          ana_text.count(BANNER_BEGIN) == 1)
    check("the inline markers are present exactly twice",
          ana_text.count(INLINE_BEGIN) == 2,
          f"found {ana_text.count(INLINE_BEGIN)}")
    check("the banner is ABOVE the verdict-in-one-line",
          ana_text.find(BANNER_BEGIN) < ana_text.find("**Verdict in one line"))
    check("an inline marker sits AT the verdict-in-one-line",
          ana_text.find("**Verdict in one line:")
          < ana_text.find(INLINE_BEGIN)
          < ana_text.find("Cost: 4 arms"))
    check("an inline marker sits at section 5 item 3",
          ana_text.find("3. **The loop and the copy are the same circuit")
          < ana_text.rfind(INLINE_BEGIN)
          < ana_text.find("4. **The penalty is not free.**"))
    check("no marker text leaked into the body",
          "P7-WITHDRAWAL" not in a_body)

    if MANIFEST.exists():
        man = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for fname, body in (("P6_RESULT.md", r_body),
                            ("P6_ANALYSIS.md", a_body)):
            want = man["files"][fname]["body_sha256"]
            check(f"{fname}: the body matches the blessed hash (not stale)",
                  sha256_text(body) == want,
                  f"on disk {sha256_text(body)[:16]} vs blessed {want[:16]}")
    else:
        check("the manifest exists", False,
              "no runs/p6_withdrawal_manifest.json")

    print()
    print("=" * 76)
    print(f"{PASS} passed, {FAIL} failed")
    print("=" * 76)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
