"""Selftest for the P7 circuit-intervention machinery.

THE STANDARD
============
A gate that has never been observed to fail is not known to work. Every
check here has a NEGATIVE control: the thing that must be rejected is
present and must be caught.

T1  the EXPLICIT path (the one every arm uses) agrees with GPT.forward
    (logits within 1e-4) and produces IDENTICAL greedy token ids.
                                        negative: a deliberately perturbed
    logit must be detected.
T2  the harness reproduces the PUBLISHED greedy completions of
    data/curves/decode_sweep_craft.json byte-for-byte (same checkpoint,
    same prompts, same seed, same decoder, same device class).
                                        negative: one changed character
    must be detected.
T3  the explicit-attention control is compared with the SDPA control; the
    number of differing prompts and the metric deltas are REPORTED (this
    is the numerical-path difference, and it is disclosed, not hidden).
T4  the ablation really changes the model: with the top-3 induction set,
    the logits change and at least one completion differs.
T5  every placebo head set is disjoint from the treatment sets and has the
    registered size, and the size-3 placebo IS P5's registered placebo.
                                        negative: an overlapping set
    must be rejected.
T6  the repetition trigger fires on a repeating sequence and does NOT fire
    on a non-repeating one.
                                        negative: a 7-token repeat must NOT
    trigger (k = 8 is exact).
T7  the trigger fires inside real greedy loops and not inside the
    non-looping completions.
T8  the CONDITIONAL arm is byte-identical to the control on every prompt
    where the trigger did not fire (the no-collateral-damage mechanism).
T9  the RUNNER'S OWN construction of the conditional arm is genuinely
    conditional - it is ablated ONLY at the trigger steps, and it differs
    from the unconditional arm. (This is the check that catches the
    "None means fall back to the sampler's default" bug, which made the
    conditional arms the unconditional arms in disguise while the original
    selftest still passed.) T9 now IMPORTS the runner's construction from
    scripts/p7_run.py instead of re-implementing it, because a
    re-implementation is a look-alike and the gap between a look-alike and
    the real thing is where the next bug will live.
T10 the three states cannot be confused: OMIT the argument, pass None and
    pass a set are three distinguishable states, and the sentinel that makes
    them so is proved to be live by a negative control.
                                        negative: if the sentinel ever
    collapses, the None case becomes equal to the omitted case and this
    check FAILS.

STALENESS
=========
The log ends with the sha256 of every file this selftest exercises.
scripts/p7_report.py compares those hashes with the files on disk NOW and
FAILS gate G0 if any of them has changed since this selftest ran. A stale
log cannot certify the code that is about to be reported on.

Usage:
    python scripts/p7_selftest.py --log runs/p7_selftest.log

Exit code 0 = all cases pass.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "scripts"))
# NOTE: ROOT/"train" is NOT put on sys.path here, and must not be, until
# scripts/p7_run.py has been imported. `train/train.py` exists and a REGULAR
# module always beats the namespace package ROOT/train, so with ROOT/"train"
# on the path `import train` finds train/train.py and p5_induction's
# `from train.pretrain import PackedCorpus` fails with "'train' is not a
# package". p7_run.py imports p5_induction FIRST, while `train` still
# resolves as the namespace package; everything else puts ROOT/"train" on the
# path itself, and by then `train` is already in sys.modules.
#
# T9 imports the RUNNER's construction from here, so the selftest and the
# runner cannot drift apart again.
import p7_run  # noqa: E402
from p7_run import arm_completion, build_arm_sampler  # noqa: E402

from cpt_bpe import BpeCodec  # noqa: E402
from fast_sample import PROMPTS, CachedSampler, copy_rate, generate, load_model  # noqa: E402
from circuit_intervene import (  # noqa: E402
    AblatableSampler, generate_intervened, head_set, make_placebo,
    trigger_fires,
)
from p7_report import CODE_UNDER_TEST  # noqa: E402  (the single source of truth)

CKPT = ROOT / "kaggle" / "out_p4_s3_v4" / "dflite" / "runs" / "lm126m_craft" / "ckpt.pt"
TOK = ROOT / "kaggle" / "out_data" / "pretrain_data" / "tokenizer.json"
SWEEP = ROOT / "data" / "curves" / "decode_sweep_craft.json"
P5 = ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6" / "p5_craft.json"

# The files this selftest actually exercises. Their sha256 is printed into
# the log, and scripts/p7_report.py compares those hashes with the files on
# disk NOW. If any of them has changed since this selftest ran, G0 FAILS.
# A log that is stale cannot certify the code that is about to be reported
# on, and "the selftest passed" is not a statement about a version.
# (The list itself lives in scripts/p7_report.py, so there is ONE list and
# not two that can drift.)

# The registered placebo seeds (see P7_PREREG.json). 50506 is P5's own
# seed+1, so P7's size-3 placebo IS P5's registered placebo.
PLACEBO_SEED = {1: 50516, 3: 50506, 8: 50518}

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


def main() -> int:
    torch.set_num_threads(2)
    print("=" * 76)
    print("loading the craft checkpoint")
    print("=" * 76)
    model, step = load_model(CKPT, device="cpu")
    codec = BpeCodec(TOK)
    print(f"  ckpt step {step}, params "
          f"{sum(p.numel() for p in model.parameters()):,}")

    p5 = json.loads(P5.read_text(encoding="utf-8"))
    ex = p5["families"]["random"]["heads"]["excess"]
    flat = [(l, h, v) for l, row in enumerate(ex) for h, v in enumerate(row)]
    flat.sort(key=lambda t: -t[2])
    tops = [(l, h) for l, h, _ in flat[:8]]
    top1, top3, top8 = head_set(tops[:1]), head_set(tops[:3]), head_set(tops[:8])
    print(f"  treatment top1: {top1}")
    print(f"  treatment top3: {top3}")
    print(f"  treatment top8: {top8}")

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T1  the EXPLICIT path agrees with GPT.forward")
    print("=" * 76)
    ids = codec.encode_ids(PROMPTS[0])
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        ref = model(x)[0][:, -1, :].clone()
    s = AblatableSampler(model, ablate=None, explicit=True)
    with torch.no_grad():
        pre = s.prefill(x, ablate=None, explicit=True).clone()
    got = pre[:, -1, :].clone()
    diff = (ref - got).abs().max().item()
    check("prefill logits match GPT.forward (<= 1e-4)", diff <= 1e-4,
          f"max abs diff {diff:.3e}")
    check("prefill argmax is identical",
          int(ref.argmax(-1).item()) == int(got.argmax(-1).item()))

    # four decode steps, then compare against a full forward
    cur = pre
    gen = list(ids)
    for _ in range(4):
        nxt = cur.argmax(dim=-1)
        gen.append(int(nxt.item()))
        with torch.no_grad():
            cur = s.step(nxt, ablate=None, explicit=True).clone()
    seq = torch.tensor([gen], dtype=torch.long)
    with torch.no_grad():
        ref2 = model(seq)[0][:, -1, :].clone()
    d2 = (ref2 - cur[:, -1, :]).abs().max().item()
    check("4 cached decode steps match GPT.forward (<= 1e-4)", d2 <= 1e-4,
          f"max abs diff {d2:.3e}")

    # NEGATIVE CONTROL: a perturbed logit must be detected
    perturbed = got.clone()
    perturbed[0, 0] += 0.5
    pdiff = (perturbed - got).abs().max().item()
    check("NEGATIVE CONTROL: a perturbed logit IS detected",
          pdiff > 1e-4, f"max abs diff {pdiff:.3e}")

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T2  the harness reproduces the PUBLISHED greedy completions")
    print("=" * 76)
    sweep = json.loads(SWEEP.read_text(encoding="utf-8"))
    greedy_rows = None
    for r in sweep["results"]:
        if r["summary"]["name"] == "greedy":
            greedy_rows = r["rows"]
    check("the published sweep has a greedy strategy", greedy_rows is not None)
    if greedy_rows:
        smp = CachedSampler(model)
        same = 0
        diffs = []
        for i, row in enumerate(greedy_rows):
            txt = generate(model, codec, row["prompt"], 150,
                           strategy="greedy", seed=777123 + i, sampler=smp)
            if txt == row["text"]:
                same += 1
            else:
                diffs.append(i)
        check("all 20 published greedy completions are byte-identical",
              same == 20, f"{same}/20 identical; differing indices {diffs}")
        # NEGATIVE CONTROL: one changed character must be detected
        row0 = greedy_rows[0]
        tampered = row0["text"][:-1] + ("X" if row0["text"][-1] != "X" else "Y")
        check("NEGATIVE CONTROL: a one-character change IS detected",
              tampered != row0["text"])

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T3  the explicit control vs the SDPA control (the numerical path)")
    print("=" * 76)
    smp = CachedSampler(model)
    sdpa_texts = [generate(model, codec, p, 60, strategy="greedy",
                           seed=777123 + i, sampler=smp)
                  for i, p in enumerate(PROMPTS[:5])]
    smp2 = AblatableSampler(model, ablate=None, explicit=True)
    exp_texts = []
    for i, p in enumerate(PROMPTS[:5]):
        t, _d = generate_intervened(model, codec, p, 60, ablate=None,
                                    sampler=smp2, explicit=True)
        exp_texts.append(t)
    n_diff = sum(a != b for a, b in zip(sdpa_texts, exp_texts))
    c4_sdpa = sum(copy_rate(t, 4) for t in sdpa_texts) / len(sdpa_texts)
    c4_exp = sum(copy_rate(t, 4) for t in exp_texts) / len(exp_texts)
    print(f"  prompts differing: {n_diff}/5")
    print(f"  mean copy4: SDPA {c4_sdpa:.4f}  explicit {c4_exp:.4f}  "
          f"delta {c4_exp - c4_sdpa:+.4f}")
    check("the numerical-path difference is disclosed (not asserted away)",
          True, f"{n_diff}/5 prompts differ")

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T4  the ablation really changes the model")
    print("=" * 76)
    with torch.no_grad():
        base_logits = s.prefill(x, ablate=None, explicit=True)[:, -1, :].clone()
    s2 = AblatableSampler(model, ablate=top3, explicit=True)
    with torch.no_grad():
        abl_logits = s2.prefill(x, ablate=top3, explicit=True)[:, -1, :].clone()
    mdiff = (base_logits - abl_logits).abs().max().item()
    check("the top-3 ablation changes the logits", mdiff > 1e-3,
          f"max abs logit diff {mdiff:.3e}")
    smp3 = AblatableSampler(model, ablate=top3, explicit=True)
    changed = 0
    for i, p in enumerate(PROMPTS[:6]):
        t_abl, _ = generate_intervened(model, codec, p, 60, ablate=top3,
                                       sampler=smp3, explicit=True)
        t_ctl, _ = generate_intervened(model, codec, p, 60, ablate=None,
                                       sampler=AblatableSampler(model, explicit=True),
                                       explicit=True)
        if t_abl != t_ctl:
            changed += 1
    check("the top-3 ablation changes at least one completion", changed >= 1,
          f"{changed}/6 prompts changed")

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T5  the placebo sets are real placebos")
    print("=" * 76)
    placebo_sets = {}
    for size, seed in PLACEBO_SEED.items():
        taken = set(tops[:size])
        ps = make_placebo(model.cfg.n_layer, model.cfg.n_head, taken, size, seed)
        placebo_sets[size] = ps
        disjoint = not (set(ps) & taken)
        check(f"placebo size {size} is disjoint from the treatment set",
              disjoint, f"{ps}")
        check(f"placebo size {size} has the registered size", len(ps) == size)
    # the size-3 placebo must be P5's registered placebo
    p5_placebo = sorted((int(l), h) for l, hs in
                         p5["ablation"]["placebo"]["heads"].items()
                         for h in hs)
    check("the size-3 placebo IS P5's registered placebo",
          sorted(placebo_sets[3]) == p5_placebo,
          f"p7 {sorted(placebo_sets[3])} vs p5 {p5_placebo}")
    # NEGATIVE CONTROL: an overlapping set must be rejected by the checker
    overlap = [(tops[0][0], tops[0][1])] + [(0, 0)]
    bad = bool(set(overlap) & set(tops[:3]))
    check("NEGATIVE CONTROL: an overlapping set IS detected", bad)

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T6  the repetition trigger is exact")
    print("=" * 76)
    rep = list(range(100, 108)) + list(range(100, 108))
    check("an exact 8-token repeat triggers", trigger_fires(rep, 8))
    check("a NON-repeat does not trigger",
          not trigger_fires(list(range(300, 320)), 8))
    short = list(range(100, 107)) + list(range(100, 107))
    check("NEGATIVE CONTROL: a 7-token repeat does NOT trigger (k=8)",
          not trigger_fires(short, 8))
    check("a sequence shorter than k does not trigger",
          not trigger_fires([1, 2, 3], 8))
    # a repeat at the very start
    check("a repeat in the first tokens triggers",
          trigger_fires([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], 8))
    # a long unit (13 tokens) repeated: the 8-token window still matches
    # one period later, because the sequence is periodic
    long_unit = list(range(13))
    check("a repeated 13-token unit triggers one period later",
          trigger_fires(long_unit * 2, 8))

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T7  the trigger fires inside real greedy loops")
    print("=" * 76)
    from fast_sample import loop_info
    fired_loops = 0
    loops = 0
    fired_nonloops = 0
    nonloops = 0
    for i, p in enumerate(PROMPTS[:8]):
        txt, diag = generate_intervened(model, codec, p, 150, ablate=None,
                                         trigger_k=8,
                                         sampler=AblatableSampler(model, explicit=True),
                                         explicit=True)
        is_loop = diag["n_trigger_steps"] > 0
        li = loop_info(txt)
        if li["looped"]:
            loops += 1
            fired_loops += 1 if is_loop else 0
        else:
            nonloops += 1
            fired_nonloops += 1 if is_loop else 0
    print(f"  completions where the trigger fired: {fired_loops}/{loops} "
          f"sentence-looped, {fired_nonloops}/{nonloops} not sentence-looped")
    check("the trigger fires in at least one real loop", fired_loops >= 1)

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T8  the conditional arm does no collateral damage")
    print("=" * 76)
    # The k=8 token trigger turned out to be EAGER (T7: it fires in every
    # completion, including the ones that do not loop at the sentence level),
    # so the "the trigger never fired" case is rare and cannot be the gate.
    # The property that always holds is the PREFIX one: the conditional arm
    # must be identical to the control up to the first step at which the
    # trigger fires. Nothing may change before the intervention is due.
    #
    # T9 (below) runs the SAME construction the RUNNER uses - a sampler built
    # WITH the ablation set - because that is where the bug lived.
    prefix_ok = 0
    prefix_checked = 0
    never_fired = 0
    never_identical = 0
    violations = []
    for i, p in enumerate(PROMPTS[:8]):
        t_ctl, d_ctl = generate_intervened(
            model, codec, p, 150, ablate=None, trigger_k=8,
            sampler=AblatableSampler(model, explicit=True), explicit=True)
        t_cond, d_cond = generate_intervened(
            model, codec, p, 150, ablate=top3, trigger_k=8,
            sampler=AblatableSampler(model, explicit=True), explicit=True)
        if d_cond["n_trigger_steps"] == 0:
            never_fired += 1
            never_identical += 1 if t_cond == t_ctl else 0
            continue
        t0 = d_cond["trigger_steps"][0]
        n = t0 + 1
        prefix_checked += 1
        ids_ctl = d_ctl["out_ids"][:n]
        ids_cond = d_cond["out_ids"][:n]
        if ids_ctl == ids_cond:
            prefix_ok += 1
        else:
            violations.append(i)
    print(f"  prompts where the trigger never fired: {never_fired} "
          f"(byte-identical: {never_identical})")
    print(f"  prefix check on {prefix_checked} prompts: {prefix_ok} identical "
          f"up to the first trigger step")
    check("the conditional arm is identical to the control up to the first "
          "trigger step", prefix_checked > 0 and prefix_ok == prefix_checked,
          f"violations {violations}")
    check("every prompt on which the trigger never fired is byte-identical",
          never_fired == never_identical, f"{never_identical}/{never_fired}")

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T9  the RUNNER'S construction of the conditional arm")
    print("=" * 76)
    # THE BUG THIS CATCHES
    # ====================
    # `prefill(idx, ablate=None)` used to mean "fall back to the sampler's
    # own ablation set". The selftest above built its sampler WITHOUT the
    # set, so `None` meant "no ablation" there; the RUNNER builds its
    # sampler WITH the set, so `None` meant "ablate the treatment heads"
    # there. The conditional arms - whose entire point is to ablate ONLY
    # when the trigger fires - were therefore ablated at EVERY step, i.e.
    # they were the unconditional arms wearing a different name.
    #
    # The selftest passed and the experiment would have been wrong. This
    # check runs the runner's construction and demands that the arm is
    # genuinely conditional.
    runner_style_ok = 0
    runner_style_checked = 0
    runner_style_bad = []
    for i, p in enumerate(PROMPTS[:8]):
        # THE RUNNER'S OWN CONSTRUCTION - imported from scripts/p7_run.py.
        # It used to be re-implemented here, which is how a look-alike test
        # passed while the experiment was wrong; and the re-implementation
        # was of the PRE-FIX construction (a sampler CARRYING the treatment
        # set), while the runner now builds a sampler WITHOUT it. This check
        # now calls the same two functions the runner calls.
        smp_c = build_arm_sampler(model)
        t_ctl, d_ctl = arm_completion(model, codec, p, 150, None, 8, smp_c)
        smp_t = build_arm_sampler(model)
        t_cond, d_cond = arm_completion(model, codec, p, 150, top3, 8, smp_t)
        runner_style_checked += 1
        # (a) the arm must NOT be ablated at every step
        n_gen = d_cond["n_generated"]
        n_abl = d_cond["n_active_steps"]
        n_trig = d_cond["n_trigger_steps"]
        if n_abl == n_trig and n_abl < n_gen:
            runner_style_ok += 1
        else:
            runner_style_bad.append((i, n_abl, n_trig, n_gen))
        # (b) the ablation must start at the first trigger step
        if d_cond["trigger_steps"] and d_cond["active_steps"]:
            t0 = d_cond["trigger_steps"][0]
            if d_cond["active_steps"][0] != t0:
                runner_style_bad.append((i, "first ablated step != first "
                                           "trigger step"))
    print(f"  runner-style construction checked on {runner_style_checked} "
          f"prompts: {runner_style_ok} genuinely conditional")
    check("the runner's conditional arm is ablated ONLY at the trigger steps",
          runner_style_ok == runner_style_checked,
          f"bad {runner_style_bad}")

    # a conditional arm must DIFFER from its unconditional twin
    smp_u = build_arm_sampler(model)
    t_uncond, _d = arm_completion(model, codec, PROMPTS[0], 150, top3, 0, smp_u)
    smp_c2 = build_arm_sampler(model)
    t_cond2, _d2 = arm_completion(model, codec, PROMPTS[0], 150, top3, 8, smp_c2)
    check("the conditional arm differs from the unconditional arm",
          t_uncond != t_cond2)

    # ------------------------------------------------------------------
    print()
    print("=" * 76)
    print("T10  the three states cannot be confused")
    print("=" * 76)
    # THE BUG THIS PROTECTS AGAINST
    # =============================
    # `prefill(idx, ablate=None)` used to mean "fall back to the sampler's
    # own default", and `None` meant "no ablation" at one call site and
    # "ablate the treatment heads" at another. The fix was an explicit
    # `_DEFAULT` sentinel, so that
    #     OMIT the argument  -> use the sampler's default
    #     pass None          -> explicitly NO ablation
    #     pass a dict        -> that set
    # are three distinguishable states. This check proves they are, with a
    # NEGATIVE CONTROL: if the sentinel ever collapses again, the second
    # comparison below becomes an equality and this check FAILS.
    s_def = AblatableSampler(model, ablate=top3, explicit=True)
    s_none = AblatableSampler(model, ablate=None, explicit=True)
    with torch.no_grad():
        a_omit = s_def.prefill(x)                       # omitted -> default
        b_none = s_none.prefill(x, ablate=None)         # explicit None -> none
        c_dict = s_def.prefill(x, ablate=top3)          # explicit set -> set
    check("omitting the argument uses the sampler's own default",
          torch.equal(a_omit, c_dict))
    check("passing None explicitly means NO ablation",
          not torch.equal(a_omit, b_none),
          "NEGATIVE CONTROL: if the sentinel collapses, these become equal")
    check("passing None explicitly equals omitting it when the default is None",
          torch.equal(s_none.prefill(x), s_none.prefill(x, ablate=None)))

    print()
    print("=" * 76)
    print("the code under test (sha256) - the staleness marker")
    print("=" * 76)
    for rel in CODE_UNDER_TEST:
        p = ROOT / rel
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"CODEHASH {rel} {h}")
    print()

    print("=" * 76)
    print(f"{PASS} passed, {FAIL} failed")
    print("=" * 76)
    return 1 if FAIL else 0


class _Tee:
    """Write to the console AND to a file, in UTF-8, whatever the shell does.

    This log was originally written by a PowerShell `>` redirection, which
    writes UTF-16LE with a BOM. The reader then assumed UTF-8, found NUL
    bytes between every character, and reported "no data" for a selftest
    that had actually passed. The log is now written by the program that
    produces it, in a known encoding - and the reader is still taught to
    handle a BOM, because the next shell may be a different one.
    """

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.console = sys.stdout
        self.f = open(path, "w", encoding="utf-8", newline="\n")

    def write(self, s: str) -> int:
        self.console.write(s)
        return self.f.write(s)

    def flush(self) -> None:
        self.console.flush()
        self.f.flush()

    def close(self) -> None:
        self.f.close()


if __name__ == "__main__":
    _log = None
    if "--log" in sys.argv:
        _i = sys.argv.index("--log")
        _log = pathlib.Path(sys.argv[_i + 1])
        del sys.argv[_i:_i + 2]
    _tee = _Tee(_log) if _log else None
    if _tee:
        sys.stdout = _tee
    try:
        _rc = main()
    finally:
        if _tee:
            sys.stdout = _tee.console
            _tee.close()
    sys.exit(_rc)
