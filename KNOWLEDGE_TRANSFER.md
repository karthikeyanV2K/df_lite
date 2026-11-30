# KNOWLEDGE TRANSFER - how this project works and how to continue it

**Purpose:** everything needed to continue this project without the person who
started it. Written 2026-11-21. The project is deliberately built so that the
knowledge lives in the files, not in anyone's head: every decision is
preregistered in JSON before compute is spent, every result is written to a
document that states its own verdict, and every command that has to work on
someone else's machine has a check that proves it works.

**If you read nothing else:** read §2 (what is settled), §4 (how to continue),
§5 (the traps - this is where the real knowledge is) and §7 (the accounts).

---

## 1. What this is

A from-scratch English language model, built as a **research instrument**, not
as a product. The point is to make claims that can be falsified on a $0
budget: measure a mechanism white-box, preregister predictions before
running, and publish negative results honestly.

The working model is **126M parameters** (16 layers, 12 heads, 768 wide, 1024
context, 16k BPE tokenizer), trained from random initialization on **1.47B
tokens** of a 2B-token English corpus, on **free Kaggle T4 GPUs**. A 44M
model with the *same token budget* (2.88x fewer parameters) is the control
for "was the extra capacity worth it".

Everything runs on Kaggle's free tier: 30 GPU-hours/week, 2x T4, no cash.

---

## 2. What is settled (do not re-litigate these)

| # | Question | Answer | Evidence |
|---|---|---|---|
| P4 | Does 126M beat 44M at a fixed token budget? | **Yes.** val loss 3.2787 vs 3.5340 = **-0.2553 nats** for 2.17x the wall-clock. | `P4_RESULT.md` |
| P5 | Does a from-scratch 126M have an induction circuit? | **Yes.** second-copy top-1 acc **0.6551**, gain **+9.503 nats**; zero-ablating the top-3 heads removes **71.1%** of the gain for **+2.6%** val loss. Random-init control: 0.0000. Placebo: 1.0%. | `P5_RESULT.md` |
| P5b | Is the circuit specific to the bigger model? | **No.** the 44M base has the same circuit (base L9H0 excess 0.848 > craft L6H6 0.826); craft has 19 heads >=0.10 excess vs base 5. | `P5_RESULT.md` |
| P6a | Why does generation repeat, and what stops it? | It is an **argmax attractor**, not a training-data problem. Under greedy the copy is the argmax at **100%** of the model's own copy positions. Sampling fixes it: **temp 1.0 + top-k 50** (or **top-p 0.9**) takes loops 30% -> 0%, copy8 0.660 -> 0.000, distinct-2 0.249 -> 0.985. | `data/curves/DECODE_SWEEP.md`, `data/curves/metric_audit.json` |
| P6 | Can a *training-side* penalty break the loop without erasing induction? | **No — and the penalty is the wrong tool.** It breaks the loop (copy8 **-0.746**, CI [-0.811, -0.680]) **by destroying the induction circuit** (second-copy acc 0.674 -> 0.040; the top-3 ablation removes 69.5% of the control's gain and **nothing** of the treated model's), costs 0.06-0.14 nats, and the smallest dose (λ=16) beats every larger one on **both** axes. **The decoding fix is better and free.** | `P6_RESULT.md`, `P6_ANALYSIS.md` |
| P7 | Is the induction circuit *what makes* the loop? | **No — this corrected a published claim of ours.** Removing the induction heads at decode time, with the circuit demonstrably gone (G3) and the placebo intact (G2), **did not break the loop**: the sentence-level loop rate went **up**, 35% -> 60%. *The repetition is a generic argmax attractor; the induction circuit is one route into it, not the mechanism of it.* | `P7_RESULT.md`, `PAPER.md` §5.5 |

### The one-paragraph version

Training-side repetition work had already been done and did not fix this
failure. The real cause is an argmax attractor: the model copies its own
output because at a repeated context it puts **0.95** probability on the
copied token (natural text: 0.836) and the runner-up is only 0.017. P5 found
the mechanism - a two-head induction circuit, verified causal by ablation.
P6 then ran the training-side counterfactual and showed the penalty is the
**wrong tool**: it breaks the loop by destroying that very circuit, and it
costs quality. P7 then tested the joint claim directly and **falsified it**:
removing the circuit at decode time, with the circuit demonstrably gone,
**did not break the loop**. So the copy capability and the loop are **not**
the same thing - the loop is the argmax attractor, and induction is one way
into it. **The decoding fix (temp 1.0 + top-k 50, or top-p 0.9) remains the
answer**, and the best circuit intervention found reaches copy8 -0.193 with 0
of 20 completions made worse.

---

## 3. The map

```
X:\Ai\df_lite\
  model/gpt.py              the model (16L/12H/768d). NEVER MODIFIED by any experiment.
  train/pretrain.py         the original trainer (DDP, cosine LR, z-loss)
  train/pretrain_ul.py      P6 trainer: same forward, + repeated-context unlikelihood penalty
  train/cpt_bpe.py          the tokenizer (16k BPE, trained from scratch)
  eval/fast_sample.py       validated KV-cached sampler + the decoder zoo
  eval/p5_induction.py      the circuit read - BYTE-IDENTICAL, do not edit
  scripts/p6_eval.py        P6 generation read (greedy, 200 tokens, paired stats)
  scripts/p6_report.py      renders the gate table from the session artefacts
  scripts/p6_report_selftest.py  8 scenarios proving the report path works
  scripts/build_p6_kernel.py     generates the Kaggle notebook from the sources
  scripts/p6_push_check.py       proves the notebook == the registration
  scripts/loop_pressure.py       the measurement behind the P6 lambda ladder
  scripts/metric_audit.py        which repetition metric actually sees the failure
  scripts/copy_pressure.py       p(copy) at repeated contexts
  scripts/repeat_prevalence.py   how often repeats occur in natural text
  data/curves/              all the analysis outputs (JSON + DECODE_SWEEP.md)
  runs/p5/                  the P5 circuit reads (the format p6_report.py parses)
  kaggle/push_p6/           the P6 notebook + kernel metadata - PUSH-READY
  P6_PREREG.json            the registered experiment + amendments A1-A4
  P6_RUNBOOK.md             push / watch / read / report, step by step
```

**Not in the archive:** the 2B-token corpus (`train.bin`, 3.8 GB) and the
model checkpoints (`ckpt.pt`, 1.44 GB each). They live on Kaggle datasets
`karthikeyanv2k/p6-lm44m-pretrain-data` and `karthikeyanv2k/p4-craft-ckpts`,
and copies sit in `kaggle/out_data/` and `kaggle/out_p4_s3_v4/`. The archive has
their sha256 hashes so you can tell whether you have the right ones.

> **A note on the corpus slug.** The corpus also exists as the OUTPUT of the
> Phase-2 kernel `karthikeyanv2k/lm44m-pretrain-data` — that is a *notebook*,
> not a dataset, and Kaggle will not let a dataset take that slug (it reports
> the collision as a *title* problem, which is misleading). The dataset copy
> under `p6-lm44m-pretrain-data` is the one to use for a new kernel's
> `dataset_sources`; the kernel-output copy is for `kernel_sources`.

---

## 4. How to continue

### 4a. ~~The one live experiment~~ — DONE. Do not re-run it.

> **The P6 experiment is CLOSED** (four arms, a control, a paired bootstrap with
> 10,000 resamples, thresholds fixed before any arm was trained). Its verdict
> was **G1 PASS / G3 FAIL**, and P7 has since falsified the joint claim its
> verdict implied. **Do not re-run P6.** The commands below are kept only so
> that a reader can see exactly what was run; running them again would spend
> ~4 h of Kaggle quota to reproduce a result that is already final.
>
> The command sequence that was run:
>
> ```powershell
> cd X:\Ai\df_lite
> python scripts\build_p6_kernel.py      # regenerate the notebook from the sources
> python scripts\p6_notebook_compile_check.py   # every code cell must compile
> python scripts\p6_dataset_check.py     # the inputs must exist on Kaggle
> python scripts\p6_push_check.py --remote      # MUST print PASS
> python scripts\p6_push_check_selftest.py      # MUST print PASS (8 cases)
> kaggle kernels push -p kaggle\push_p6
> kaggle kernels status karthikeyanv2k/p6-anti-repetition-penalty
> kaggle kernels output karthikeyanv2k/p6-anti-repetition-penalty -p kaggle\out_p6
> python scripts\p6_report.py --runs kaggle\out_p6\dflite\runs\p6 --out P6_RESULT.md
> ```
>
> The **registered interpretation table**, for the record:
>
> | G1 (loop broken) | G3 (circuit survives) | Registered conclusion | What actually happened |
> |---|---|---|---|
> | PASS | PASS | the training-side route works; train this way AND keep the decoding fix | — |
> | PASS | FAIL | the training-side route breaks the loop by destroying the circuit; use decoding, do not try more lambda | **THIS CELL.** G1 PASS, G3 FAIL. |
> | FAIL | PASS | the penalty is safe but does not move the greedy attractor; use decoding | — |
> | FAIL | FAIL | dead end at this budget; the next route is training on the model's own generations | — |
>
> **And then P7 corrected the row's implied inference.** The registered
> conclusion for the G1-PASS/G3-FAIL cell said *"the loop and the copy are the
> same circuit at every dose that can break the loop"*. That was a **joint
> claim**, and P7 falsified it directly: removing the induction heads at decode
> time, with the circuit demonstrably gone, **did not break the loop**. The
> measurement stands; the inference does not. See `PAPER.md` §5.5.

### 4b. If you have less time

- **15 minutes**: read `P6_PREREG.json`'s `registered_predictions` and
  `interpretation_rules_registered_in_advance`. You now know the experiment
  and its verdicts without running anything.
- **1 hour**: `python scripts\p6_report_selftest.py` and
  `python scripts\p6_push_check.py` - the two gates that protect the results.
- **2 hours**: `python scripts\verify_all.py` - the one command that checks the
  whole record (self-tests, the paper's numbers against the artefacts, the
  archive's checksums, and whether the repository is really public). It
  changes nothing and prints one verdict.
- **30 minutes**: in the *second* project (`deltakeep`),
  `python runs\verify_all.py` - the same idea applied to the pretrain
  divergence record, which is where the hard measurement lessons came from.
  It runs the probes' own gates, checks that every quoted number is in its
  artefact, checks that the artefacts were produced by *this* version of
  the code that wrote them, and refuses to print a failed run's numbers.
  `--self-test` proves it can report a failure; `--deep` re-hashes the
  published corpus; `--git` checks the tree is clean and pushed.
- **Nothing needs 4 hours of quota.** The science does not depend on any
  further GPU run: P4, P5, P6, P6a and P7 are all closed, and their verdicts
  are final. The remaining GPU-free work (finishing and publishing the paper)
  is worth more than another pretrain.

### 4c. If you want to do something new instead

The highest-value next experiment, in order:

1. **Train on the model's own generations** (the route the loop-pressure
   measurement points to). The loop lives in the model's own output
   distribution; the penalty only ever saw natural text. Needs generation at
   scale on the GPU -> a separate, separately registered experiment.
   **Note:** P7 has since superseded the route's motivation — the loop is the
   argmax attractor, not the induction circuit, so "train on your own
   generations to fix the induction circuit" is no longer the obvious
   intervention. It is still the most interesting *untried* question.
2. **~~Make the two Kaggle datasets public.~~ DONE — 2026-11-29.** All five of
   the project's Kaggle datasets are now **public**, and the whole repository is
   **public on GitHub** (`https://github.com/karthikeyanV2K/df_lite`). The
   single point of failure is gone: a lapsed account no longer loses the
   corpus, the checkpoints, or the code. Verified with no token at all — the
   file lists are readable, `val.bin` downloads, and its sha256 matches the
   hash pinned in `MANIFEST.md`.
   **The companion project followed, the same day, the same way.**
   `deltakeep` is **public** at `https://github.com/karthikeyanV2K/deltakeep`
   under CC0-1.0, and its six `corpus-v3-*` datasets are public on Kaggle.
   That publication is the one place where the project's own lesson had to be
   applied twice more:
   - **the leaked tokens were redacted from the history** — and, as of
     2026-11-30, a correction: they were **NOT revoked**, despite the
     record saying so. The revocation tool could not authenticate, so the
     request was never sent, and the check that was supposed to confirm it
     used the same broken authentication and reported success. All three
     tokens are still live, and the API refuses to revoke them from this
     machine (HTTP 401); each account's owner has to delete theirs in the
     browser. Redaction removes a secret from the code; revocation removes
     it from the account. Only the second one is actually a fix, and it is
     still outstanding. See `PAPER.md` §7.1g and
     `runs/_diag_kaggle_token_liveness.py`.
   - **the remote had to be re-created**, not force-pushed, because a
     force-push replaces the ref and leaves the objects, and the old blobs
     stayed fetchable by SHA from a public repository.
   - and the verification was **an anonymous clone with the git credential
     helper emptied**, scanning every blob the server actually serves — not
     a REST call made by a tool that was holding a credential.
3. **The P6 re-read at a second seed** or at 44M, to see whether the
   circuit/attractor relationship is scale-dependent. Expensive (another
   pretrain), low information per GPU-hour.
4. **Finish and publish the paper.** This costs **no GPU quota at all** and it
   is the highest-value item on this list for the reason that matters: the
   knowledge is the deliverable, and the model is worth approximately nothing
   as a product. A third closed experiment (P7) and the withdrawal of a
   published claim are already written up; what is missing is a venue.

### 4d. The last instruction that was given, and what it produced

The instruction was *"make the work greater"* and *"protect my family"*, with
a hard deadline. It produced, in order:

| Step | Outcome |
|---|---|
| The paper | `PAPER.md` — 18 characterised gate failures plus a second-project confirmation (§7.1e), the recipe that fixed them, three closed experiments and one withdrawn claim |
| The handover | `FAMILY_HANDOVER.md` + `FAMILY_LETTER.md` + a byte-reproducible ~8 MB archive with a sidecar hash |
| **The publication** | the repository is **public on GitHub**, the datasets are **public on Kaggle**, and three third-party identities are **redacted** from both the tree and the history |
| The audit trail | `REDACTIONS.md` (public), `_private/REDACTIONS.unredacted.md` (owner only) |

> **The archive's size and member count change on every rebuild.** Read the
> hash from `df_lite_handover.zip.sha256` and the member list from the
> archive's own `CHECKSUMS.txt` — never from a document that quotes them. (The
> numbers above were stale by one rebuild before they were checked; that is
> the same failure shape as `PAPER.md` §7.1e, and it is recorded rather than
> quietly fixed.)

The publication step found one more instance of the project's own lesson, and
this time it caught **me**: the first "anonymous" verification of the public
repository was **authenticated** — `gh` is configured as git's credential
helper, so every "anonymous" fetch carried an `Authorization: Basic` header
and the test could not fail. The test was rewritten to use the REST API with
no token at all, and it immediately found a real leak: the pre-redaction
commit was still fetchable by SHA from the public repository, because a
force-push replaces the ref but does not remove the objects. The fix was to
**delete and re-create the repository** so that its object store never
contained the old blobs.

> **A check that cannot fail is not a check.** The first version of the
> publication gate was authenticated, so it would have reported "clean" no
> matter what was published.

---

## 5. The traps (the transferable part)

Every one of these was found by a test or a careful read, **not by staring at
the code**. Each is a rule, not a story.

1. **Know which axis you are indexing.** A logits tensor is `(B, 1, V)`.
   `out[0, t]` indexes the *time* axis; it raises `IndexError` for token ids
   >= 1 and silently does nothing for token id 0. Always `out[..., t]`.
   This killed three decoder-sweep strategies before it was caught.
2. **Broadcasting is not broadcasting.** `(T-1,)` against `(T-1, 1)` makes a
   `(T-1, T-1)` matrix, and then `.mean()` averages the wrong axis. One
   metric reported "the model copies 0.5% of the time" when the truth was
   94%. Compare shapes explicitly; assert the expected rank.
3. **Keep the graph.** Accumulating a loss in a Python float detaches it. The
   symptom is `'float' object has no attribute 'backward'` - a crash at the
   worst possible moment (after the run has started). Accumulate tensors.
4. **Check mask/target alignment by hand.** A repeat mask built from `x`
   (block_size tokens) instead of the full window (block_size + 1) is one
   position short; an end-position mask instead of an inclusive one is off by
   two. Write the hand-worked example into the selftest - my first "correct"
   hand-check was itself wrong and the test caught it.
5. **Never let evaluation consume the training stream.** Drawing validation
   windows from the training RNG makes the training data depend on the
   evaluation schedule, so an early-truncated arm trains on different windows
   than its peers - and nothing errors. Separate RNGs, always.
6. **A control must run the same code path.** The control arm skipped the
   mask construction entirely, so the registration's "identical code path"
   claim was literally false and the control's log carried no diagnostic.
   Build the shared machinery for every arm, even where it has no effect.
7. **Measure the failure at the granularity it occurs.** The sentence-level
   loop metric said 0.30 ("not looped") for a completion that plainly repeated
   a three-sentence unit - because the splitter broke the unit at "A.D.". A
   metric that cannot see the failure cannot certify a fix. Audit the metric
   against real failing outputs before trusting it.
8. **Verify that an intervention can fire.** A sentence-level loop breaker
   produced output byte-identical to plain greedy on every prompt (all
   deltas exactly 0.000). It was not a null result - it was an intervention
   that could never trigger, because the failure was phrase-level. Before
   believing a null, check that the mechanism was able to act.
9. **Calibrate against the distribution where the failure lives.** The lambda
   ladder was first calibrated on repeated contexts in *natural* text
   (p=0.836, runner-up 0.069). The failure happens in the model's *own*
   output, where p=0.953 and the copy is the argmax 100% of the time. The
   dose needed there is ~4x higher. This one measurement changed the whole
   design before any GPU hour was spent.
10. **On the Kaggle image, `torchrun` is broken.** Its child command resolved
    to the interpreter binary and died with an ELF/SyntaxError. Launch two
    processes with explicit `RANK`/`WORLD_SIZE`/`MASTER_ADDR`/`MASTER_PORT`
    and `CUDA_VISIBLE_DEVICES` instead (the P6 notebook does this).
11. **Correct the record in writing.** A false factual claim ("all four
    Kaggle tokens are the same account") survived into a preregistration and
    was retracted publicly in `KAGGLE_ACCOUNTS.md` and by an amendment to
    the affected prereg. Write the correction; do not quietly edit.
12. **Check the read path before the run.** The trainer has a `--selftest`
    (loss/logit equality against the model's own forward, mask hand-checks),
    the report has an 8-scenario selftest, and the push has a checker. All
    three exist because the read path is where hours are wasted.
13. **A cheap measurement is not a weaker version of an expensive one — it is
    a different measurement.** A 36-minute probe appeared to prove that a
    divergent pretraining run trains stably at a 10x smaller learning rate.
    The full 5,444-step run at that same learning rate **diverged anyway**:
    the probe was **~1.9x too short** to reach the failure it was meant to
    exclude, and it ended **+0.289 nats above its own running minimum**
    without ever coming back down. Its job is to *earn* the expensive run,
    not to replace its verdict. **Judge a probe by its SHAPE, not only its
    endpoint**: a probe that ends "not diverged yet" has measured nothing
    about stability unless it also ends **at or below its own running
    minimum**, and its length must be justified by the failure's timescale.
14. **A caveat on the page does not neutralise a conclusion that ignores
    it.** That document already said *"800 steps is not 5,444 — the re-runs
    are therefore the real test"*, one section before answering the question
    the probe could not answer. **When a document holds a caveat and a
    conclusion that disagree, the document is inconsistent and must not carry
    a verdict.**
15. **Your local copy of a published artefact can drift from the published
    one.** Three tokenizers existed on one machine. A probe fed the model
    *local* token ids instead of the *published* ones and reported a uniform
    10.07-nat loss with NaNs and degenerate text. It was caught by arithmetic
    that could not be fudged: the measured per-source losses could not
    average to the checkpoint's own embedded loss (solving for the missing
    source gave **-28 nats**). **Point a diagnostic at the artefact the
    experiment actually consumed**, and make it validate itself against a
    number the artefact already contains.
16. **A gate's scope must cover the conditions in which the failure occurs.**
    A gate asserting a state-norm bound of **200** passed on every machine
    while the trajectory's largest value was **19.5**, because it measured a
    **random-init model on random noise** while the failure needed a
    **trained model on real data**. A gate that measures the wrong thing is
    worse than no gate, because it is trusted.
17. **A slow drift in which every individual step still improves the loss is
    a flat direction, not a catastrophe.** One real optimizer step from each
    of three checkpoints improved held-out loss (-0.039, -0.053, -0.063) and
    the `lr=0` control moved exactly 0.0000, while the held-out loss rose
    7.53 -> 8.23 across the same trajectory. That rules out a bad step, a bad
    step size and a bad optimiser, and points at the **geometry**. **Look for
    the geometry before you buy more gradient steps.**
    > **⚠ WITHDRAWN IN PART (2026-11-30).** Every *measurement* in this rule
    > stands. The **inference** does not: the geometry probe was run, and the
    > drift direction raises the loss **several times more** than a random
    > direction of the same length, with a positive quadratic curvature. It is a
    > **curved** direction, not a flat one. The hypothesis was
    > falsified by its own control cell. The rule that replaces it is in
    > `PAPER.md` §7.1f: **a mechanism hypothesis needs a control cell**, because
    > a measurement with no control cannot tell "this direction is special"
    > from "every direction is like this".
18. **Do not quote a number that belongs to an artefact that changes.** This
    file, `PAPER.md` and `FAMILY_LETTER.md` all quoted the handover
    archive's size and member count, and all three were stale by one rebuild.
    Read the hash from the sidecar and the member list from the archive's own
    `CHECKSUMS.txt`.
19. **A tied parameter can silently void a perturbation.** The output head and
    the embedding were *one tensor*. The checkpoint still carried both keys, and
    `load_state_dict` wrote the unchanged second key over the perturbed first
    one — so the group moved **nothing** and reported a rise of exactly
    `+0.0000`. The probe read that `+0.0000` as a scientific finding for a
    whole run. *A zero in a group-decomposition probe is more often a broken
    probe than an inert group.*
20. **Count parameters the way the model does, not the way the checkpoint
    does.** `named_parameters()` gave **121** tensors; `state_dict()` gave
    **129** keys. Every length, every cosine and the random-direction control
    were computed in a space where one tensor was counted twice — and the
    control was voided as well, because the random values drawn for the two
    aliases disagreed and only one survived the load.
21. **Compare like with like.** A gradient on one source compared against a
    curve on *another* source is not a Taylor check. The check "failed" only
    because it compared a fineweb gradient with a mix-weighted curve; on a
    like-for-like basis the two agreed to **4%**. *A "FAILED" consistency
    check is sometimes an objective mismatch, and the two demand opposite
    responses.*
22. **A mechanism hypothesis needs a control cell.** A measurement with no
    control cannot tell *"this direction is special"* from *"every direction is
    like this"*. The "flat direction" hypothesis for the slow drift was killed
    by the random-direction control it never had: the drift direction raises
    the loss several times more than random directions of the same length. The
    control was worth more than the hypothesis.
23. **State the regime of a measurement in the units the system operates in.**
    "The loss along the optimiser's update direction" was first taken at
    `alpha = 1` on a *unit-normalised* vector — a step of norm ~10, about
    **10,000×** the real one. At the real scale the same quantity changed sign
    and changed meaning.
24. **"The corrected probe" is not a state a project reaches once.** The probe
    that had just fixed three defects had **two more of its own**, both found
    only when it was run **in full** rather than in its short mode — a mode
    that is convenient for iteration and that can *hide a defect*. Every probe
    needs **its own gate**, and the gate must be exercised against the probe
    **as it will actually be run**.
25. **A gate that has never been seen to fail is a gate nobody has tested.**
    The sign check was verified by **reintroducing the bug**, at which point
    the self-test reported four failures and exited non-zero.
26. **Name the objective of every number, including the ones inside your own
    reconciliation table.** Three arms of the table whose job was to reconcile
    two measurements were read on **two different functions**. They coincided
    in the probe's short mode because the only source *was* that source; the
    full run has three, and they diverge.
27. **Do not type a number that an artefact can produce.** Every table in the
    second project's geometry write-up is **rendered** from its JSON by a
    script, with a `--check` mode that reports whether the document still
    matches. A quick run's ratio and a first run's R² values were once
    quoted side by side — both true, from different runs.
28. **A field you write is not a field you filled.** The second project's
    artefact carried a `"checkpoints": {}` entry that was **initialised and
    never populated**, so it read as *"no checkpoints were used"* while the
    write-up quoted three. Nothing read it, so nothing complained.
29. **An artefact must name the code that produced it, and a record must have
    one front door.** The artefact records the sha256 of the probe that wrote
    it, so "this artefact was produced by the final version of the probe" is
    checkable rather than assumed. And the whole divergence record is checked
    by **one** read-only command that prints **one table with one verdict**,
    with its own proof that it can report a failure. *A record that cannot be
    checked with one command is not a record; it is a folder.*
30. **Two heavy jobs will kill each other, and the symptom will not name the
    cause.** On 2026-11-30 two CPU probes died within 13 seconds of each other,
    both with `0xc0000005` in `VCRUNTIME140.dll` — the *same* fault offset in
    both, which is the evidence that the fault was in the machine and not in
    either probe. The cause was in the **Windows event log**
    (`Microsoft-Windows-Resource-Exhaustion-Detector`, event 2004), not in
    anything the probes wrote: the second probe had been launched while the
    first was still running, because nothing in the workflow could *see* that
    the first was still alive.
31. **A process's working set and its commit charge are different numbers, and
    the failure mode of the second one is an access violation, not an
    exception.** Measured on the same machine: one 8-sequence forward+backward
    had a working set of 7.8 GB and a **commit charge of 18.0 GB**. Windows
    commits the second happily and refuses to back it with RAM — and when it
    runs out of room the allocator faults inside the C runtime instead of
    raising `MemoryError`. A probe that raises a *clean* exception when it is
    out of memory is lucky, not typical.
32. **A probe's memory footprint is part of its cost — measure it before you
    schedule it, not after it crashes.** Chunking that forward to one sequence
    at a time cut the peak commit charge by **5.3×** (18.0 GB → 3.4 GB) and
    made it about **2% faster**, because smaller GEMMs are marginally more
    efficient. The mathematics was unchanged: a mean over equal-length
    sequences is the mean of the per-sequence means. The benchmark that found
    this cost **31 seconds of CPU** — it was the difference between a probe
    that runs and a probe that takes the machine down with it. A benchmark
    that refuses to run without headroom is worth ten that always run.
33. **A 0-byte log is a crash symptom, not "no output".** Python block-buffers
    stdout when it is redirected, so a crashed probe left an empty log file
    that read as *"it printed nothing"*. Run probes with `python -u`.
34. **A probe must not be able to erase an hour of work by being interrupted.**
    The artefact is now written **after every checkpoint**, and the probe
    writes to it by **merging** rather than overwriting — so a partial run
    cannot destroy a previous measurement. *An artefact must not lose
    information when it is re-run.*
35. **A defect shared by two probes cannot be found by either probe's own
    arithmetic.** PyTorch's `Optimizer.load_state_dict` keeps the saved state
    **tensors by reference** when no dtype/device conversion is needed, and
    `opt.step()` updates `exp_avg`/`exp_avg_sq` **in place**. So every arm
    that loaded the same checkpoint's optimiser state advanced a **shared**
    momentum — and the arm that zeroed the momentum destroyed it for the arm
    after it. The symptom was a consistent ~2× discrepancy against an
    independent probe. **Every check inside each probe agreed with itself**;
    only the check that compared the two probes could see that both were
    wrong in the same way. *An internal consistency check is not a correctness
    check.*
36. **A control that fires is worth more than a run that passes.** The gate
    that caught the defect above had been registered **before** the arms ran,
    and it was allowed to say no. It cost about an hour of CPU and it was
    free. Had the two probes agreed, the same defect would have shipped into
    a published number. *Register the gate before the experiment, and let it
    say no.*
37. **Copy a saved state before you load it into something that will mutate
    it.** `copy.deepcopy` the checkpoint's optimiser state before every
    `load_state_dict`. A saved state is not a constant: loading it twice and
    stepping twice gives two different optimisers, and the second starts from
    the first one's momentum.
38. **A gradient must be computed at the state it claims to describe.** In the
    same probe, one arm's gradient was computed after another arm had stepped
    the model — so it was the gradient at the *stepped* weights. Reload the
    base state before every gradient.
39. **Preserve the artefact of a failed run.** The failed run's JSON and log
    are kept, with their STATUS and the diagnosis. *A failed run that is
    deleted teaches nothing and can be repeated by the next person.*
40. **A tool that prints a credential error is not evidence about the
    credential.** The Kaggle CLI refused every command by calling a **live**
    token "expired" — the introspection response omitted the `active` field
    the client required, and the client's type **defaults a missing field to
    `False`**. The sibling endpoint answered HTTP 200 with the same token and
    the same headers; the kernels endpoint answered 401 for every auth shape.
    *Calibrate a diagnostic against a known-good signal on the same host
    before believing it, and never tell someone to rotate a credential until
    a control call has shown the credential is what is broken.*
41. **A verifier must be able to report ALIVE.** "Is this credential dead?"
    is only answerable by a check that can also say "no, it is working". The
    project's own token — live, known — is the calibration: a checker that
    calls it dead is void. *The family-token revocation was "verified" by a
    checker that reported the owner's known-live token as dead.*
42. **A tool that dies before the write has not written.** The revocation run
    exited at `KaggleApi().authenticate()` — an exception, not a failed HTTP
    call — and nothing in the output said the request was never sent. *Print
    the thing that proves the request left.*
43. **A tool and its check can be broken in the same direction, and then they
    agree with each other.** That is what happened: the tool could not
    authenticate, and the check could not authenticate, and both pointed at
    "the credential is dead". *A check that only agrees with itself is not a
    check — and the tool that makes the check's world is part of the check.*

---

## 6. The method (why the results are believable)

1. **Preregister before compute.** Thresholds, seeds, prompts, metrics,
   control cells, the cost estimate and - crucially - the *interpretation
   table for every possible outcome* are written before any arm runs
   (`P6_PREREG.json`).
2. **Amend only before data.** Every amendment so far (A1-A4) happened before
   any arm was trained, each with a stated reason and the evidence for it.
   After an arm exists, thresholds do not move.
3. **One-shot reads.** A read is a measurement, not a selection knob. No
   re-reads with different protocols to fish for a nicer number.
4. **A real control.** A0 runs the same code path with the penalty off and
   sees the same data windows in the same order, so the difference is
   attributable to the intervention and not to 65.5M extra training tokens.
5. **Intervals, not vibes.** Paired bootstrap over prompts (10,000
   resamples, fixed seed), exact McNemar for paired binary outcomes.
6. **Mechanism gates next to behavioural gates.** G5 asks "did the
   intervention actually change the model's distribution?" - without it, a
   behavioural null is ambiguous between "the hypothesis is false" and "the
   intervention was too weak".
7. **Negative results are results.** The headline of P5 is that the circuit
   was *already present* in the 44M base - a negative result about the 126M
   - published rather than buried.
8. **Cost discipline.** $0 cash, no GPU on the laptop, background CPU jobs
   capped at 2 threads and below-normal priority so the machine stays usable.

---

## 7. Accounts, quota, and the things that can be lost

**Kaggle accounts** (see `KAGGLE_ACCOUNTS.md` for the forensic detail):

| token file | account | owner | quota in the current window |
|---|---|---|---|
| `access_token`, `access_token.acc2` | the author's own account | the author | ~13.9 h left (30 h/week, 16.11 h spent) |
| `access_token.acc1` | a family member's account | someone else | 30 h unused |
| `access_token.acc3` | a family member's account | someone else | 30 h unused |
| `access_token.acc4` | a family member's account | someone else | 30 h unused |

> The placeholder names above are **not** the real account names — the real
> ones are what `runs/_diag_kaggle_token_liveness.py` prints, measured from the
> server. They are deliberately not written here, because this file goes into
> an archive that gets copied around.

Tokens live in `C:\Users\karth\.kaggle\access_token*`. **Three of the four
accounts belong to other people** - their quota and their data are theirs, and
using them for this project is their owners' decision, not the author's.

> **All four tokens are LIVE (measured 2026-11-30).** The family tokens were
> believed to be revoked and are not — see §4's note and `SECURITY.md` in the
> deltakeep repository. The API refuses to revoke them from this machine
> (HTTP 401); each account's owner has to delete their token at
> <https://www.kaggle.com/settings/account>.

**The fragile part:** the corpus and the craft checkpoint are **private
datasets on the author's account**. If that account is closed or lapses, the
only other copies are on this disk (`kaggle/out_data/pretrain_data/train.bin`
and `kaggle/out_p4_s3_v4/.../ckpt.pt`). Keep them, and make the datasets
public if the project should outlive the account.

**On disk:** `X:\Ai\df_lite` is 23.3 GB, of which ~20 GB is duplicated
binaries (the same craft checkpoint is stored four times, the tokenized
corpus ~60 times). The unique, irreplaceable content is the code and the
result documents - a few MB. Back those up first; the rest is recoverable.

---

## 8. Do not do these

- **Do not change a threshold after an arm has trained.** The whole value of
  this project is that the numbers were pinned in advance.
- **Do not "fix" the sentence-level loop metrics and re-report the old
  results.** The metric audit exists to show the old metric was blind; the
  old results stay as they were, with the audit attached.
- **Do not edit `eval/p5_induction.py`.** It is byte-identical to P5's read
  on purpose; its sha256 is pinned in the preregistration.
- **Do not modify `model/gpt.py`.** Every experiment re-implements the
  forward from the same submodules and proves equality in a selftest, so the
  model file stays the control.
- **Do not run GPU work on the laptop**, and keep background CPU jobs at 2
  threads.
- **Do not use the other three Kaggle accounts without their owners'
  explicit agreement.**
- **Do not re-run P6.** It is closed, its verdict is final, and P7 has already
  falsified the joint claim its verdict implied. Re-running it would spend
  ~4 h of quota to reproduce a result that exists.
- **Do not launch another deltakeep GPU run until the mechanism is known.**
  The learning rate has been ruled out as the amplifier (the Adam update ratio
  is bounded and shrinking, and one real optimizer step still improves
  held-out loss), the corpus has been independently verified, and the state
  explosion has been measured and closed. Another learning-rate sweep would be
  guessing at a symptom — and the two-point extrapolation that suggested 3e-6
  would work is **explicitly untrusted** in
  `X:\Ai\Temp\deltakeep\docs\PRETRAIN_DIVERGENCE.md` §3.2.
- **Do not trust the local `data/v3` corpus for any diagnostic.** It was
  rebuilt with a different tokenizer after publication and is void. Use
  `runs/corpus_real/` (or the published Kaggle datasets) and validate against
  the checkpoint's own embedded loss first.
