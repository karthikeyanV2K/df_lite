"""P7 runner - the decode-time circuit intervention.

WHAT THIS RUNS
==============
Eleven arms on ONE checkpoint (the 126M craft model, step 45,000), all on
the CPU, all with the SAME weights, the SAME prompts, the SAME decoder and
the SAME numerical path. The arms differ ONLY in which attention heads have
their attention row zeroed, and in whether the intervention is conditional
on a repetition trigger.

  C0      the CONTROL: the explicit attention path, no ablation.
  C1a/b/c UNCONDITIONAL ablation of the top-1 / top-3 / top-8 induction
          heads (P5's excess order). The pure mechanism test.
  C2a/b/c CONDITIONAL ablation of the same three sets: the ablation is
          active only at the steps where the generated text is repeating
          itself (the k=8 trigger).
  C3a/b/c the PLACEBO controls: random head sets of the same size, drawn
          with P5's exact rule and disjoint from the treatment set.
  R1      the published deterministic decode-time reference
          (no_repeat_4gram greedy), read on the model's own SDPA path.

WHY THE CONTROL USES THE EXPLICIT PATH
======================================
SDPA cannot zero a single head's attention row, so every ablated arm must
use an explicit softmax(QK^T)V path. If the control used SDPA, a difference
between control and treatment would be confounded with the numerical path.
So the control uses the explicit path too, and the explicit-vs-SDPA
difference is measured separately and DISCLOSED (it is the G0 report).

WRITES
======
runs/p7/<arm>.json    one file per arm, written as soon as the arm finishes
                      (so a crash never loses a completed arm; --resume
                      skips the arms whose file already exists)
runs/p7/circuit.json  the P5 circuit read under each head set (gate G3)
runs/p7/g5.json       the copy-pressure read under each head set (gate G5)
runs/p7/p7_results.json  everything, assembled by --report

Usage:
    python scripts/p7_run.py --arms C0 C1a C1b --threads 1
    python scripts/p7_run.py --circuit --g5 --threads 1
    python scripts/p7_run.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "scripts"))
# NOTE: ROOT/"train" is deliberately NOT on sys.path yet. `train/train.py`
# exists, and a REGULAR module always beats a namespace package, so with
# ROOT/"train" on the path `import train` finds train/train.py and
# `from train.pretrain import PackedCorpus` fails with "'train' is not a
# package". p5_induction must therefore be imported FIRST, while `train`
# still resolves as the namespace package ROOT/train. Everything that needs
# ROOT/"train" (fast_sample, cpt_bpe, pretrain_ul) puts it there itself.
import p5_induction  # noqa: E402

THREADS = int(os.environ.get("DFLITE_THREADS", "2"))
if THREADS > 0:
    torch.set_num_threads(THREADS)
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
try:
    os.nice(5)
except (AttributeError, OSError):
    pass

from fast_sample import PROMPTS, CachedSampler, generate, load_model, loop_info  # noqa: E402
from cpt_bpe import BpeCodec  # noqa: E402
from circuit_intervene import (  # noqa: E402
    AblatableSampler, generate_intervened, head_set, make_placebo,
)
from p6_eval import (  # noqa: E402
    copy_k, distinct_n, max_rep_phrase, mcnemar_exact, paired_bootstrap,
    phrase_loop_k,
)

CKPT = ROOT / "kaggle" / "out_p4_s3_v4" / "dflite" / "runs" / "lm126m_craft" / "ckpt.pt"
TOK = ROOT / "kaggle" / "out_data" / "pretrain_data" / "tokenizer.json"
P5JSON = ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6" / "p5_craft.json"
VAL_BIN = ROOT / "kaggle" / "out_data" / "pretrain_data" / "val.bin"
OUTDIR = ROOT / "runs" / "p7"

# Registered seeds (see P7_PREREG.json). 50506 is P5's own `seed + 1`, so
# P7's size-3 placebo IS P5's registered placebo.
PLACEBO_SEED = {1: 50516, 3: 50506, 8: 50518}
TRIGGER_K = 8
BOOTSTRAP_SEED = 987654
N_BOOTSTRAP = 10000


# --------------------------------------------------------------------------
# the registered head sets
# --------------------------------------------------------------------------
def build_sets() -> dict:
    p5 = json.loads(P5JSON.read_text(encoding="utf-8"))
    ex = p5["families"]["random"]["heads"]["excess"]
    flat = [(l, h, v) for l, row in enumerate(ex) for h, v in enumerate(row)]
    flat.sort(key=lambda t: -t[2])
    tops = [(l, h) for l, h, _ in flat[:8]]
    cfg = p5["meta"]["config"]
    out = {
        "top1": head_set(tops[:1]),
        "top3": head_set(tops[:3]),
        "top8": head_set(tops[:8]),
        "top_order": tops,
        "excess": {f"L{l}H{h}": v for l, h, v in flat[:12]},
        "n_layer": cfg["n_layer"],
        "n_head": cfg["n_head"],
    }
    for size, seed in PLACEBO_SEED.items():
        out[f"placebo{size}"] = head_set(
            make_placebo(cfg["n_layer"], cfg["n_head"], set(tops[:size]),
                         size, seed))
    return out


ARM_SPECS = {
    "C0":  {"kind": "control", "set": None,       "trigger_k": 0},
    "C1a": {"kind": "uncond",   "set": "top1",     "trigger_k": 0},
    "C1b": {"kind": "uncond",   "set": "top3",     "trigger_k": 0},
    "C1c": {"kind": "uncond",   "set": "top8",     "trigger_k": 0},
    "C2a": {"kind": "cond",     "set": "top1",     "trigger_k": TRIGGER_K},
    "C2b": {"kind": "cond",     "set": "top3",     "trigger_k": TRIGGER_K},
    "C2c": {"kind": "cond",     "set": "top8",     "trigger_k": TRIGGER_K},
    "C3a": {"kind": "uncond",   "set": "placebo1", "trigger_k": 0},
    "C3b": {"kind": "uncond",   "set": "placebo3", "trigger_k": 0},
    "C3c": {"kind": "uncond",   "set": "placebo8", "trigger_k": 0},
    "R1":  {"kind": "reference", "set": None,      "trigger_k": 0},
}
PRIMARY = "C1b"
PRIMARY_PLACEBO = "C3b"


def score_rows(rows: list[dict]) -> dict:
    agg = {
        "loop_rate": float(np.mean([r["looped"] for r in rows])),
        "loops": int(sum(r["looped"] for r in rows)),
        "sent_share": float(np.mean([r["max_sentence_share"] for r in rows])),
        "copy4": float(np.mean([r["copy4"] for r in rows])),
        "copy8": float(np.mean([r["copy8"] for r in rows])),
        "copy12": float(np.mean([r["copy12"] for r in rows])),
        "max_rep_phrase": float(np.mean([r["max_rep_phrase"] for r in rows])),
        "phrase_loop8_rate": float(np.mean([r["phrase_loop8"] for r in rows])),
        "distinct_2": float(np.mean([r["distinct_2"] for r in rows])),
        "distinct_3": float(np.mean([r["distinct_3"] for r in rows])),
        "words": float(np.mean([r["words"] for r in rows])),
        "n": len(rows),
    }
    return agg


def row_metrics(text: str, extra: dict | None = None) -> dict:
    info = loop_info(text)
    r = {
        "text": text,
        "looped": bool(info["looped"]),
        "max_sentence_share": float(info["max_sentence_share"]),
        "n_sentences": int(info["n_sentences"]),
        "copy4": copy_k(text, 4),
        "copy8": copy_k(text, 8),
        "copy12": copy_k(text, 12),
        "max_rep_phrase": max_rep_phrase(text),
        "phrase_loop8": bool(phrase_loop_k(text, 8)),
        "distinct_2": distinct_n(text, 2),
        "distinct_3": distinct_n(text, 3),
        "words": len(text.split()),
    }
    if extra:
        r.update(extra)
    return r


# --------------------------------------------------------------------------
# THE RUNNER'S CONSTRUCTION
# --------------------------------------------------------------------------
# These two functions ARE the runner. scripts/p7_selftest.py's T9 imports
# THEM, rather than re-implementing them, because a re-implementation is a
# look-alike and a look-alike is exactly where the next bug will live.
#
# The rule this encodes (P7 amendment A2): the sampler is built WITHOUT the
# ablation set, and the set is passed EXPLICITLY to every forward call.
# `AblatableSampler.prefill/step` treat an OMITTED `ablate` as "use my
# default", so a sampler that CARRIES the treatment set is one refactor away
# from ablating the conditional arms at every step - which is exactly the bug
# that was found here (the conditional arms were the unconditional arms in
# disguise, while the selftest passed).
def build_arm_sampler(model) -> AblatableSampler:
    """The runner's sampler for an intervened arm: no treatment set inside."""
    return AblatableSampler(model, ablate=None, explicit=True)


def arm_completion(model, codec, prompt: str, max_new: int,
                   ablate: dict | None, trigger_k: int,
                   sampler: AblatableSampler) -> tuple[str, dict]:
    """Generate ONE completion for an intervened arm, the way the runner does.

    Returns (text, diagnostic). The diagnostic's `n_active_steps` is the
    number of steps at which the intervention was actually applied - it is
    counted from the executed operation, not from the intent.
    """
    return generate_intervened(model, codec, prompt, max_new, ablate=ablate,
                               trigger_k=trigger_k, sampler=sampler,
                               explicit=True)


# --------------------------------------------------------------------------
# the generation arms
# --------------------------------------------------------------------------
def run_generation_arms(arms: list[str], sets: dict, max_new: int,
                        n_prompts: int, seed: int, resume: bool) -> None:
    model, step = load_model(CKPT, device="cpu")
    codec = BpeCodec(TOK)
    prompts = PROMPTS[:n_prompts]
    OUTDIR.mkdir(parents=True, exist_ok=True)

    for arm in arms:
        spec = ARM_SPECS[arm]
        out_path = OUTDIR / f"{arm}.json"
        if resume and out_path.exists():
            print(f"[{arm}] exists, skipping (resume)", flush=True)
            continue
        t0 = time.time()
        ablate = sets[spec["set"]] if spec["set"] else None
        rows = []
        if spec["kind"] == "reference":
            smp = CachedSampler(model)
            for i, p in enumerate(prompts):
                txt = generate(model, codec, p, max_new, strategy="greedy",
                               no_repeat_ngram=4, seed=seed + i, sampler=smp)
                rows.append(row_metrics(txt))
        else:
            # The sampler is built WITHOUT the ablation set, and the set is
            # passed EXPLICITLY to every forward call. That is belt and
            # braces: `AblatableSampler.prefill/step` treat an omitted
            # `ablate` as "use my default", so a sampler that CARRIES the
            # treatment set is one refactor away from ablating the
            # conditional arms at every step - which is exactly the bug
            # that was found and fixed here (P7 amendment A2).
            #
            # The construction itself lives in build_arm_sampler() and
            # arm_completion() so that the selftest can exercise THE SAME
            # OBJECT rather than a look-alike of it.
            smp = build_arm_sampler(model)
            for i, p in enumerate(prompts):
                txt, diag = arm_completion(
                    model, codec, p, max_new, ablate,
                    spec["trigger_k"], smp)
                rows.append(row_metrics(txt, {
                    "n_trigger_steps": diag["n_trigger_steps"],
                    "n_ablated_steps": diag["n_active_steps"],
                    "first_trigger_step": (diag["trigger_steps"][0]
                                           if diag["trigger_steps"] else None),
                    "ids": diag["out_ids"],
                }))
        res = {
            "arm": arm,
            "kind": spec["kind"],
            "head_set_name": spec["set"],
            "head_set": {str(k): v for k, v in ablate.items()} if ablate else None,
            "trigger_k": spec["trigger_k"],
            "ckpt": str(CKPT),
            "ckpt_step": step,
            "max_new": max_new,
            "seed": seed,
            "n_prompts": len(prompts),
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "summary": score_rows(rows),
            "rows": rows,
            "wall_s": time.time() - t0,
        }
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False),
                            encoding="utf-8")
        a = res["summary"]
        print(f"[{arm}] {spec['kind']:9s} set={str(spec['set']):9s} "
              f"loop {a['loop_rate']:5.1%}  copy8 {a['copy8']:.3f}  "
              f"maxrep {a['max_rep_phrase']:5.1f}w  sent_share "
              f"{a['sent_share']:.3f}  d2 {a['distinct_2']:.3f}  "
              f"words {a['words']:.0f}  ({res['wall_s']:.0f}s)", flush=True)


# --------------------------------------------------------------------------
# G3: the circuit read under each head set
# --------------------------------------------------------------------------
def run_circuit(sets: dict) -> None:
    """P5's own read (eval/p5_induction.py, byte-identical, UNMODIFIED),
    applied to each head set.

    The random family is P5's registered PRIMARY. The control gain is
    re-measured in this session so the comparison is paired.
    """
    import p5_induction as p5

    model, _ = p5.load_model(CKPT, random_init=False, seed=50505)
    vocab = model.cfg.vocab_size
    seqs = p5.make_sequences("random", 128, 64, vocab, 50505, None)

    out = {"ckpt": str(CKPT), "seed": 50505, "n_seq": 128, "L": 64,
           "family": "random", "control": {}, "sets": {}}
    t0 = time.time()
    ctl = p5.run_family(model, seqs, 64, 16, ablate=None)
    out["control"] = {"gain": ctl["gain"], "acc1_second": ctl["acc1_second"],
                      "logp_second": ctl["logp_second"],
                      "per_seq_gain": ctl["per_seq_gain"]}
    print(f"  control: gain {ctl['gain']:+.3f} acc1 {ctl['acc1_second']:.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

    for name in ("top1", "top3", "top8", "placebo1", "placebo3", "placebo8"):
        abl = sets[name]
        r = p5.run_family(model, seqs, 64, 16, ablate=abl)
        red = 1.0 - (r["gain"] / ctl["gain"]) if ctl["gain"] else float("nan")
        out["sets"][name] = {
            "heads": {str(k): v for k, v in abl.items()},
            "gain": r["gain"], "acc1_second": r["acc1_second"],
            "logp_second": r["logp_second"],
            "gain_reduction": red,
            "per_seq_gain": r["per_seq_gain"],
        }
        print(f"  {name:9s}: gain {r['gain']:+.3f} "
              f"acc1 {r['acc1_second']:.4f}  reduction {red:+.1%}", flush=True)

    # a paired bootstrap on the per-sequence gain, treatment vs control
    for name in ("top3", "placebo3"):
        a = np.array(out["sets"][name]["per_seq_gain"])
        b = np.array(ctl["per_seq_gain"])
        out["sets"][name]["gain_delta_vs_control"] = paired_bootstrap(
            a, b, N_BOOTSTRAP, BOOTSTRAP_SEED)
    out["wall_s"] = time.time() - t0
    (OUTDIR / "circuit.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {OUTDIR / 'circuit.json'}", flush=True)


# --------------------------------------------------------------------------
# G5: the copy-pressure read under each head set
# --------------------------------------------------------------------------
def run_g5(sets: dict) -> None:
    """The P6 copy-pressure protocol (6 val windows, seed 20261120, k=8),
    measured with and without the head ablation.

    The control is measured through the SAME explicit forward as the
    treatment, so the comparison is paired on the numerical path. The
    model's own SDPA path is measured too, as a third reading, so the
    published 0.836 can be confirmed rather than assumed.
    """
    import p5_induction as p5
    # `train` is a NAMESPACE package (train/ has no __init__.py) and
    # train/train.py exists, so a REGULAR module always beats it. The
    # import must therefore be `train.pretrain_ul`, not a bare
    # `pretrain_ul` - the bare form is only importable when ROOT/train is
    # on sys.path, and putting it there is exactly what shadows the
    # namespace package that p5_induction needs.
    from train.pretrain_ul import copy_mask

    model, _ = p5.load_model(CKPT, random_init=False, seed=50505)
    rng = np.random.default_rng(20261120)
    corpus = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    hi = len(corpus) - 1024 - 1
    starts = rng.integers(0, hi, size=6)
    rows = [np.asarray(corpus[s:s + 1024]).astype(np.int64) for s in starts]
    masks = [torch.from_numpy(copy_mask(r, 8))[1:] for r in rows]

    def measure(ablate) -> dict:
        per = []
        for r, m in zip(rows, masks):
            x = torch.from_numpy(r[None, :])
            logits, _ = p5.forward_capture(model, x, 64, ablate=ablate,
                                            want_heads=False)
            probs = torch.softmax(logits[0].float(), dim=-1)
            tgt = x[0, 1:]
            mm = m.to(probs.device)
            if not bool(mm.any()):
                continue
            p_tgt = probs[:-1].gather(1, tgt.unsqueeze(1)).squeeze(1)[mm]
            top_i = probs.max(dim=-1).indices
            is_top = (top_i[:-1] == tgt)[mm]
            masked = probs[:-1].clone()
            masked.scatter_(1, tgt.unsqueeze(1), -1.0)
            runner = masked.max(dim=-1).values[mm]
            per.append({
                "n": int(mm.sum()),
                "p_target_mean": float(p_tgt.mean()),
                "p_target_median": float(p_tgt.median()),
                "greedy_is_copy_rate": float(is_top.float().mean()),
                "runner_up_mean": float(runner.mean()),
            })
        return {
            "n_positions": int(sum(p["n"] for p in per)),
            "p_target_mean": float(np.mean([p["p_target_mean"] for p in per])),
            "p_target_median": float(np.mean([p["p_target_median"] for p in per])),
            "greedy_is_copy_rate": float(np.mean([p["greedy_is_copy_rate"] for p in per])),
            "runner_up_mean": float(np.mean([p["runner_up_mean"] for p in per])),
        }

    out = {"ckpt": str(CKPT), "seed": 20261120, "windows": 6, "block": 1024,
           "k": 8, "control_explicit": measure(None), "sets": {}}
    print(f"  control (explicit): {out['control_explicit']}", flush=True)
    for name in ("top1", "top3", "top8", "placebo3"):
        out["sets"][name] = measure(sets[name])
        print(f"  {name:9s}: {out['sets'][name]}", flush=True)
    (OUTDIR / "g5.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {OUTDIR / 'g5.json'}", flush=True)


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------
def run_report(max_new: int, n_prompts: int, seed: int) -> None:
    arms = {}
    for name in ARM_SPECS:
        p = OUTDIR / f"{name}.json"
        if p.exists():
            arms[name] = json.loads(p.read_text(encoding="utf-8"))
    if "C0" not in arms:
        raise SystemExit("the control arm C0 has not been read")
    ctl = arms["C0"]
    comps = {}
    for name, m in arms.items():
        if name == "C0":
            continue
        c8a = np.array([r["copy8"] for r in ctl["rows"]])
        c8b = np.array([r["copy8"] for r in m["rows"]])
        mr_a = np.array([r["max_rep_phrase"] for r in ctl["rows"]])
        mr_b = np.array([r["max_rep_phrase"] for r in m["rows"]])
        ss_a = np.array([r["max_sentence_share"] for r in ctl["rows"]])
        ss_b = np.array([r["max_sentence_share"] for r in m["rows"]])
        lp_a = np.array([r["looped"] for r in ctl["rows"]])
        lp_b = np.array([r["looped"] for r in m["rows"]])
        same = sum(a["text"] == b["text"]
                   for a, b in zip(ctl["rows"], m["rows"]))
        comps[name] = {
            "copy8_delta": paired_bootstrap(c8b, c8a, N_BOOTSTRAP, BOOTSTRAP_SEED),
            "max_rep_phrase_delta": paired_bootstrap(mr_b, mr_a, N_BOOTSTRAP, BOOTSTRAP_SEED),
            "sent_share_delta": paired_bootstrap(ss_b, ss_a, N_BOOTSTRAP, BOOTSTRAP_SEED),
            "loop_mcnemar": mcnemar_exact(lp_a, lp_b),
            "loop_rate_delta": float(lp_b.mean() - lp_a.mean()),
            "n_identical_texts": int(same),
        }

    # G4: the conditional arm must not change anything before it is due.
    #
    # The k=8 token trigger turned out to be EAGER (it fires in every
    # completion, including the ones that do not loop at the sentence level),
    # so the "the trigger never fired" case is rare and cannot be the gate.
    # The property that always holds is the PREFIX one: the conditional arm
    # must be identical to the control, token for token, up to the first
    # step at which the trigger fires. Nothing may change before the
    # intervention is due.
    g4 = {}
    for name in ("C2a", "C2b", "C2c"):
        if name not in arms:
            continue
        rows = arms[name]["rows"]
        ctl_rows = ctl["rows"]
        never = [i for i, r in enumerate(rows)
                 if r.get("n_trigger_steps", 0) == 0]
        viol = [i for i in never
                if rows[i]["text"] != ctl_rows[i]["text"]]
        prefix_ok = 0
        prefix_checked = 0
        prefix_viol = []
        for i, r in enumerate(rows):
            t0 = r.get("first_trigger_step")
            if t0 is None:
                continue
            n = int(t0) + 1
            prefix_checked += 1
            if (r.get("ids") or [])[:n] == (ctl_rows[i].get("ids") or [])[:n]:
                prefix_ok += 1
            else:
                prefix_viol.append(i)
        g4[name] = {"n_never_fired": len(never), "n_violations": len(viol),
                    "violation_indices": viol,
                    "n_fired": len(rows) - len(never),
                    "prefix_checked": prefix_checked,
                    "prefix_identical": prefix_ok,
                    "prefix_violations": prefix_viol}
        print(f"G4 {name}: never fired {len(never)} (violations {len(viol)}); "
              f"prefix identical {prefix_ok}/{prefix_checked}", flush=True)

    circuit = None
    if (OUTDIR / "circuit.json").exists():
        circuit = json.loads((OUTDIR / "circuit.json").read_text(encoding="utf-8"))
    g5 = None
    if (OUTDIR / "g5.json").exists():
        g5 = json.loads((OUTDIR / "g5.json").read_text(encoding="utf-8"))

    out = {"meta": {"max_new": max_new, "n_prompts": n_prompts, "seed": seed,
                    "strategy": "greedy", "device": "cpu",
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "n_bootstrap": N_BOOTSTRAP,
                    "primary_arm": PRIMARY, "control": "C0",
                    "primary_placebo": PRIMARY_PLACEBO},
           "arms": {k: {"summary": v["summary"], "kind": v["kind"],
                        "head_set": v["head_set"],
                        "head_set_name": v["head_set_name"],
                        "trigger_k": v["trigger_k"]}
                    for k, v in arms.items()},
           "comparisons": comps,
           "g4_no_collateral": g4,
           "circuit": circuit,
           "g5": g5}
    (OUTDIR / "p7_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUTDIR / 'p7_results.json'}", flush=True)
    for name, c in comps.items():
        d = c["copy8_delta"]
        print(f"  {name} vs C0: copy8 {d['delta']:+.3f} "
              f"[{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]  "
              f"identical texts {c['n_identical_texts']}/20", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None,
                    help="the generation arms to run (default: all)")
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--seed", type=int, default=777123)
    ap.add_argument("--threads", type=int, default=THREADS)
    ap.add_argument("--resume", action="store_true",
                    help="skip an arm whose output file already exists")
    ap.add_argument("--circuit", action="store_true")
    ap.add_argument("--g5", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    sets = build_sets()
    if args.report:
        run_report(args.max_new, args.prompts, args.seed)
        return
    if args.circuit:
        print("== the circuit read (G3) ==", flush=True)
        run_circuit(sets)
    if args.g5:
        print("== the copy-pressure read (G5) ==", flush=True)
        run_g5(sets)
    arms = args.arms if args.arms else list(ARM_SPECS)
    if args.arms is not None:
        # an EXPLICIT arm list: run exactly those
        run_generation_arms(args.arms, sets, args.max_new, args.prompts,
                            args.seed, args.resume)
    elif not (args.circuit or args.g5 or args.report):
        # no mode flag at all: run every arm
        print("== the generation arms ==", flush=True)
        run_generation_arms(list(ARM_SPECS), sets, args.max_new, args.prompts,
                            args.seed, args.resume)


if __name__ == "__main__":
    main()
