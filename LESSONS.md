# THE FIELD MANUAL
### Everything we learned running real science on $0 of compute — and the checks that now catch each failure

**For:** my family, and anyone who has to trust this work without reading the code.
**By:** the author. **Date:** 2026-11-29.
**Sources:** two public repositories (`df_lite`, `deltakeep`), four preregistrations,
six result documents, and ~11,000 lines of code that mostly exists to catch mistakes.

---

## How to use this book

Read **§0** if you have ten minutes. Read **§1–§5** if you want to run
anything like this yourself. **§6** is the actual science. **§7** is the
catalogue you will come back to.

Every rule in this book has three parts:

> **THE RULE** — one sentence you can act on.
> **WHAT HAPPENED** — the real event, with real numbers, so you can recognise
> the pattern in your own work.
> **THE CHECK** — the thing to build so you never have to learn it twice.

Nothing in here is advice from a textbook. Every rule was bought with GPU
hours, uploads, or a wrong number in a public paper. Where something is still
a hypothesis, it says so.

---

## 0. The whole thing in one page

**What was built.** Two language models, trained from scratch — our own
tokenizer, our own weights, random initialisation — on an identical corpus
for an identical **1,474,560,000 tokens** each, differing only in size
(43.7M vs 125.9M parameters). **Five** preregistered experiments. Everything on
Kaggle's free tier. **$0 cash**, and not one GPU-hour on the family's laptop.

**What we found.**

1. **Capacity buys a small, honest, still-growing loss gap** — 0.255 nats at
   1.47B tokens, with the same sign in 44 of 45 independent evaluations. It
   costs 2.17× the wall clock per token. The smaller model *looked* better
   early; that was a learning-rate warmup artefact, and saying so is part of
   the result.

2. **The induction circuit — the mechanism that lets a model copy a pattern it
   just saw — is not an emergent property of scale.** The 43.7M model, on
   exactly the same tokens, already has a dominant induction head whose
   measured strength *exceeds* the 125.9M model's best. Scale at this budget
   bought head *count* (19 strong heads vs 5), not a stronger mechanism.

3. **Degenerate repetition is a decoding bug, not a training bug.** Greedy
   decoding puts a repeated 8-gram in 20 of 20 completions. Temperature 1.0
   with top-k 50 drives the self-copy rate to ~0 at **zero** training cost and
   zero quality cost. We then ran the preregistered training-side fix to find
   out what it costs: it breaks the loop **by destroying the induction
   circuit** (second-copy accuracy 0.674 → 0.040, and the causal head
   ablation that removes 69.5% of the circuit's gain in the control now
   removes *nothing*), it costs 0.06–0.14 nats of quality, and the smallest
   dose in the ladder beats every larger one on *both* axes. **The training
   fix buys a worse copy rate than a temperature and pays for it with a
   destroyed capability.**

4. **And then we checked whether the circuit was really the cause — and it
   was not.** This one is worth more than the other three together, because
   it is a **correction of our own published claim**. We had concluded that
   "the loop and the copy are the same circuit". That conclusion rested on
   two inferences stacked on top of each other, and two stacked inferences
   are one inference with extra steps. So we tested it *directly*: remove the
   induction heads from a model that was never trained, **at decode time only**
   (no penalty, no gradient, no weight change, 0 GPU-hours), and watch the
   loop. The circuit went away — 71.1% of the induction gain, exactly as P5
   measured — the random-head placebo did not — and **the loop did not break.
   The sentence-level loop rate went *up*, 35% → 60%.** Some completions got
   much better, some got much worse; it was a reshuffle, not a fix.

   **The corrected statement:** *the repetition is a generic argmax attractor,
   and the induction circuit is one route into it, not the mechanism of it.*
   The best circuit intervention we found (conditional on an 8-token
   self-repeat trigger) reaches copy8 −0.193 and makes **0 of 20** completions
   worse — genuinely useful, and still 3.8× worse than four lines of decoder
   logic. **The decoding fix is still the answer.**

   What this teaches: **a joint claim needs a test that can kill it.** Two
   well-measured facts do not add up to a third claim neither of them can
   carry. And the correction was calm rather than embarrassing for exactly
   one reason — the next experiment's preregistration said, *before any arm
   ran*: "a G1 FAIL with a healthy control means P6's central claim is WRONG
   and must be corrected in public."

**The most transferable thing we produced is not the model — it is the
instrumentation.** Nineteen characterized failure modes of automated
verification were found, **sixteen of them gates that reported success while the
thing they guarded was wrong** — and in P7's case the thing that lied was not
even a gate, it was a **diagnostic**. Then, after the verdict was published, the
*reader* turned out to be broken too: it could not read its own log and reported
"no data" about a gate that had passed 29/29, and the log it could not read was
**stale** — it predated the code it was supposed to certify. On a free tier,
where nothing sends you a bill when something breaks silently, that is the
difference between a result and a plausible fiction. §1–§5 are the lessons; §7
is the catalogue.

**And then a second project taught us the same lesson in a new disguise.** A
separate pretraining run diverged, and a **36-minute probe** appeared to fix
it — until the full run at the same learning rate diverged too. The probe had
been **~1.9× too short** to reach the failure it was meant to exclude, and it
had ended **+0.289 nats above its own running minimum** without ever coming
back down. Then two more failures in the same project: a probe that fed the
model **local token ids instead of the published ones** (three different
tokenizers on one machine) reported a uniform 10.07-nat loss with NaNs and
degenerate text — and it was caught by an arithmetic check that could not be
fudged; and a gate that asserted a state-norm bound of **200** while the
trajectory's largest value was **19.5**, because it measured a
**random-init model on random noise** while the failure needed a **trained
model on real data**. §1.14–§1.16 are those three lessons.

> **A cheap measurement is not a weaker version of an expensive one. It is a
> different measurement, and it can be wrong in ways the expensive one never
> is. Its job is to *earn* the expensive run, not to replace its verdict.**

**The model is worth approximately nothing as a product.** The knowledge is
worth something: a reproducible instrument, preregistrations whose verdicts
are already final — **including one that withdrew an earlier claim** — and a
body of hard-won procedural knowledge about running science on free compute
without being lied to by your own tooling.

---

## 1. Module 1 — The gate discipline

> **THE MASTER RULE: a gate that reports success while the thing it guards is
> wrong is worse than no gate.** It converts an unknown failure into a
> confident wrong answer, and it does so at exactly the moment the reader
> stops looking.

This is the one rule everything else in this book serves. A gate is any check
you run to decide whether something is true: a unit test, a validator, a
"does the corpus look right?" script, a status field, an exit code, a
one-line print. The failure mode is always the same shape: **the gate
returns a verdict, and the verdict is derived from something other than the
thing you care about.**

### 1.1 Check the artefact, not the report

Not the manifest. Not the metadata field. Not the exit code. **The bytes.**

The corpus builder wrote `leak_found: false` into its own manifest — and the
detector that wrote it was **not capable of producing that value**. Measured
afterwards, 3 of 40 eval windows were leaking. A second gate read
`meta.json` while the corpus actually ships `meta-<source>.json`, so it
**returned before running any gate at all**. An upload check returned `rc 0`
while uploading nothing, because the exit code was being read from a
different command.

**THE CHECK:** before trusting a verdict, find the line of code that produces
it and ask *what artefact does it read?* If the answer is "a file this
process wrote earlier", you have measured nothing.

### 1.2 Prove the fix against the real artefact, exhaustively

The instructions corpus leaked. Three plausible fixes were written, and
**two of them still leaked**. The working fix was found only by validating it
against the *real* 49,178-pair file with an exhaustive index — every eval
window against every train window, not a sample.

| fix attempted | measured result |
|---|---|
| order-independent gram guard | caught 2 of 3 known leaks; one survived |
| exact-pair dedup | does nothing — all pairs were already unique |
| group by the **exact** prompt text | still 3 of 40 eval windows leaked |
| group by a **NORMALISED** prompt key + a normalised completion-prefix key | **0 leaks**, exhaustively |

**THE CHECK:** validate a fix on the actual artefact, exhaustively if the
artefact is small enough. A fix validated on a sample is a hypothesis.

### 1.3 Give every gate a negative control

A gate that has never been observed to fail is not known to work.

The push checker for the P6 notebook has an **eight-case** selftest that
deliberately drops three modules, tampers with one byte, changes an arm,
declares a notebook slug as a dataset, and declares an id that does not match
the title. The divergence guard (below) has a real healthy 45,000-step run as
its negative control and three real diverged runs as its positive control.

**THE CHECK:** write the test that makes your gate fail. If you cannot make
it fail, it is not a gate; it is a decoration.

### 1.4 Make staleness detectable

The corpus manifest now records `leak_probe_windows`. The pipeline **rejects**
any manifest with fewer than 20 probes. A dataset built by the old, weak
detector can no longer pass verification — so the fix reaches production
without anyone having to remember to rebuild it.

**THE CHECK:** make the artefact carry the evidence that it was built with the
current code, and make the reader refuse it if that evidence is missing.

### 1.5 Make the unknown case a failure

The dataset-privacy check could return `None` — "could not tell". A `None`
that is treated as "not private" is a check that passes when it knows
nothing. It now **refuses to pass on an unknown**.

**THE CHECK:** `if unknown: FAIL`. Never `if unknown: continue`.

### 1.6 A tautology is not a guard

```python
if (p.parent / 'pretrain_data').name != 'pretrain_data':
    # use the fallback glob
```

`.name` on a constructed path is the **last component of a path
construction**, not an existence check. The condition is false for *every*
possible parent, so the branch it guards can never be taken. The compiler
accepts it, the runtime accepts it, and the failure arrives as an unrelated
assertion on a remote machine. It cost 0.01 GPU-h to find and would have cost
a full run to misdiagnose.

**THE CHECK:** for every condition you write, construct the input that makes
it **true**, and confirm your test hits it.

### 1.7 Prove the cheap thing before the expensive thing

Kaggle has two namespaces: **datasets** and **notebooks**. A dataset cannot
be created with a title that a notebook already uses, and Kaggle reports the
collision as a *title* collision. To find out which namespace a slug lives
in, we uploaded **2 × 3 GB** of corpus and read the error. A **1-byte**
dataset would have answered it in two seconds.

**THE CHECK:** before an expensive irreversible operation, run the cheapest
possible version of the same operation and read its output.

### 1.8 A check that cannot fail is not a check

The first "anonymous" verification of the published repository was
**authenticated**. `gh` is git's credential helper, so every anonymous fetch
carried an `Authorization: Basic` header — the test would have reported
"clean" no matter what was published. Rewritten to use the REST API with no
token at all, it immediately found a real leak.

**THE CHECK:** for every check that claims to be independent, prove it is
independent. Print the headers. Assert the token is absent.

### 1.9 Measure the yardstick before you blame the treatment

This one cost a whole experiment's credibility and is the most transferable
rule in the book.

The P6 experiment has a gate G0 that checks the measured copy-position rate
against a reference of **1.59%**, within a factor of 2. G0 **failed**. The
obvious reading was "the intervention was wrong". It was not.

The reference 1.59% came from a **48-window** measurement. Measured over
**1,000 windows** on the real corpus, the true rate is **0.619%** (SE
0.00008). The 48-window estimator's own bootstrap 95% CI is **[0.262%,
1.243%]**, and the probability that a 48-window run produces a value at least
as large as the reference is **0.003** — a one-in-333 tail draw. The band
built around that tail draw, [0.795%, 3.18%], **excluded the truth**. All
four arms were statistically consistent with the true rate, and the two
independent implementations of the mask agreed to a factor of **1.001**.

> **A reference that is a small-sample point estimate can be noisier than the
> band built around it.**

**THE CHECK:** every reference used in a gate must report the number of
samples it came from **and its own confidence interval**, and the band must
be at least as wide as that interval. When a gate fails, the first question
is not *"did the intervention fail?"* but *"would this gate fail on a correct
intervention?"* — and the way to answer that is to **bootstrap the
reference's own estimator**.

### 1.10 `COMPLETE` is not `SUCCESS`

Three deltakeep pretrain arms each ran four GPU-hours and each reported
kernel status `COMPLETE`. All three **diverged**: the loss started at 10.305
nats (random init for a 32,768-token vocabulary is exactly 10.398), descended
to 6.121 by step 130, and then climbed monotonically to **25.8 nats** at the
end. A model with a 25-nat loss is far worse than uniform. `COMPLETE` means
the kernel ran its step schedule; it says nothing about the model.

**THE CHECK:** read the loss trajectory of every training run, not its exit
status. And **do not publish a checkpoint from a run you have not read** —
a diverged checkpoint that exists is *worse* than no checkpoint, because the
next stage attaches it by slug and inherits the garbage silently.

### 1.11 Spend 5% of the budget to avoid spending 100%

The three arms above had all diverged, and the obvious next move was to
re-run them — 12 GPU-hours to find out whether the configuration works at
all. Instead we ran **one 800-step probe** with a single parameter changed:
**0.6 GPU-hours, 36 minutes, and it settled the question.**

| | LR 3e-4 (three failed arms) | **LR 3e-5 (the probe)** |
|---|---|---|
| loss at step 10 | 10.30 (random init) | 10.3475 |
| minimum | 6.12 @ step 130 | **5.8814 @ step 570** |
| loss at the end | 25.8 / 50.9 / 31.6 nats | **6.1708** |
| shape | descends 130 steps, then climbs for 5,300 | descends to a plateau and stays there |
| divergence guard | **FIRED** at step 270/280/290 | **did not fire** |

Same architecture, same six datasets, same mix, same seed, same 32,768-token
step, same 2-GPU DataParallel — **only the learning rate differed**. The
architecture was not untrainable; the configuration was unstable. The
default learning rate became the *measured* value instead of a guess.

Two things made the probe worth more than its 36 minutes:

1. **It was designed to double as a negative control.** The divergence
   guard (which aborts a run that walks away from its own best loss) now has
   a same-architecture, same-data, same-seed **healthy** control that must
   not fire. That is the strictest possible healthy control, because it is
   the exact model the other side of the guard exists to catch.
2. **It published no checkpoint.** A probe that leaves a checkpoint behind
   is a training run that nobody looked at. `UPLOAD_CKPT=False` made it
   impossible to mistake the probe for the real thing.

**THE CHECK:** when an expensive run has exactly one uncertain parameter,
spend ~5% of the budget varying **that parameter** before spending 100% of
it on the run. Design the probe so that it also serves as a control for
whatever gate the expensive run depends on. And **write the probe's result
down** — for a moment the single most informative GPU-hour in that project
existed only in a Kaggle log that nobody had parsed. Log files are
evidence; the write-up is the product.

### 1.12 A diagnostic can lie too — and a look-alike test proves nothing

Everything above in this module is about **gates**. This is the first time
the thing that lied was not a gate.

The experiment had eleven arms. Six of them were supposed to ablate a set of
attention heads **only** at the steps where the model's own output was
repeating itself. The implementation's forward pass took an argument
`ablate=None` and read it as *"fall back to the sampler's own default"*.

- The **selftest** built its sampler **without** the treatment set, so
  `None` meant *no ablation* there.
- The **runner** built its sampler **with** the treatment set, so `None`
  meant *ablate the treatment heads* there — at every step.

The selftest passed, 27 out of 27. The conditional arms were the
unconditional arms wearing a different name.

Two lessons, and the second is the one people skip.

**Lesson 1 — the selftest must run the runner's own construction.** The
selftest did not fail because it was weak. It failed because it was testing
a *different object* from the one that would run. Every check it made was
true of the wrong sampler. A look-alike test proves the look-alike works.

**Lesson 2 — the arm's own diagnostic was lying, and that is worse than a
gate lying.** The arm reported `n_ablated_steps = 125` on a prompt with 125
trigger steps — exactly the number a *correct* conditional arm reports —
while the model was in fact ablated at all 200 steps. The counter was
computed from the **intent** (the `use` flag that decides whether the
ablation *should* be applied), so it could not report a bug in the
mechanism that *does* the applying. It reported the plan.

A gate is supposed to be adversarial about the thing it guards. A diagnostic
has no such job — it is a readout, written next to the code it measures, and
it inherits every assumption of that code.

**Lesson 3 — and this is the one to keep: a lesson you write down is not a
lesson you have applied.** The check that was written to carry Lesson 1 —
T9, *"the RUNNER'S construction"* — **re-implemented** that construction
inline instead of importing it. And it re-implemented the **pre-fix** version
(a sampler *carrying* the treatment set) while the runner builds a sampler
*without* it. After the `_DEFAULT` sentinel both behave identically, so T9
still passed and nothing was wrong. But T9 was a **look-alike**, and the gap
between a look-alike and the real thing is where the next bug will live.
**The rule has to be applied to the check that was written to embody it**,
because that check is the one nobody re-reads.

The fix: the runner's construction is now two named functions,
`build_arm_sampler()` and `arm_completion()`, which the arm loop **calls**
and which T9 **imports**. There is only one of them, so they cannot drift
apart.

**THE CHECK:** derive every diagnostic from the **executed operation**, not
from the intent. And when a diagnostic reports something suspicious (or
something *too* convenient), make an **arithmetic prediction** that the bug
implies and check it. Here the bug implied that the broken conditional arm
was numerically identical to the unconditional arm, so the re-run
unconditional arm had to reproduce the broken one **exactly**. It did — 20/20
byte-identical completions. That single check confirmed the diagnosis, and
without it the fix would have been a guess.

The fix itself is worth copying: an explicit `_DEFAULT` sentinel, so that
*omit the argument*, *pass `None`* and *pass a dict* are three states that
cannot be confused. The runner additionally builds its sampler **without**
the treatment set and passes the set explicitly at every call, so even a
reintroduction of the fallback could not change a result. And the new
selftest check runs the runner's construction and **fails on the pre-fix
code** — a check that has never been observed to fail is not known to work.

> The pattern is now familiar: *the thing that measures the work is written
> next to the thing that does the work.* It has produced sixteen gates that
> lied and one diagnostic that lied. The defence is always the same — **make
> the checker disagree with the code when the code is wrong.**

### 1.13 A reader is part of the gate — and a log must name its version

The P7 result was read, the verdict was published, the correction was made in
public. Then the renderer ran, and said:

> **INCOMPLETE.** The gates G0 have no data, so no verdict is claimed.

But the selftest had **passed 29/29**. Three faults were stacked between the
passing selftest and the renderer.

**Fault 1 — the reader could not read its own log.** The log had been written
by a PowerShell `>` redirection, which writes **UTF-16LE with a BOM**. The
renderer read it as UTF-8, so every character was separated by a NUL byte and
the substring `passed,` never appeared. A gate reported *no data* about a
gate that had passed everything. This is the **same trap** that swallowed the
first chunk of the Kaggle log two months earlier. **A reader is part of the
gate:** the measurement was perfect and the thing that reported it was broken.
The fix: a BOM-detecting reader — and the log is now written by the program
that produces it, in a known encoding, so the shell no longer gets a vote.

**Fault 2 — the log was stale, and nothing knew.** The log was written at
18:25; the runner was changed at 18:48. The selftest had **never been run
against the code that produced the results**, and no mechanism anywhere could
have noticed. **A log must name the version it certifies.** "The selftest
passed" is not a statement about anything until you can say *which code* it
passed on. The selftest now prints the **sha256 of every file it exercises**,
and the renderer compares those hashes with the files on disk now: a changed
file makes G0 **FAIL**. A log with no marker at all also fails.

**Fault 3 — the selftest was still a look-alike.** See §1.12, lesson 3.

And because *a gate that has never been observed to fail is not known to
work*, the renderer got **its own selftest** (16 checks, all PASS) which
builds synthetic logs from the *real* current hashes and proves that G0
**fails** for: one failed check; `0 passed, 0 failed`; no summary line; a
hash that does not match the file on disk (**stale**); no staleness marker; a
missing covered file; and a missing log — and **passes** for a good log in
both UTF-8 and UTF-16LE.

**THE CHECK:** when a gate reports "no data", ask **why** before assuming the
data is missing. The question "why did a passing selftest have no data?" found
all three faults at once. And when a log is the evidence, make it carry the
**version** it is evidence about — the hash of what it actually exercised.

### 1.14 A cheap probe can settle a question it is too short to settle

This one was learned the expensive way, in a **second** project, and it is the
companion to §1.7 and §1.11.

A separate pretraining run (94.9M parameters, a gated-linear-attention state)
diverged. A **800-step** probe at a 10× smaller learning rate looked like a
fix: the loss descended to 5.88 nats and *held*. The document said so, in
bold, and cited the probe as evidence that the architecture trained stably.

Then the real **5,444-step** run was launched at that same learning rate and
**diverged anyway** — the guard fired at step 1530, and no checkpoint was
published.

The five archived traces, side by side, tell the whole story:

| run | LR | steps | minimum | @step | at the end | end − best |
|---|---|---|---|---|---|---|
| arm 1 | 3e-4 | 5,444 | 6.1209 | 130 | 25.8262 | +19.7053 |
| arm 2 | 3e-4 | 5,444 | 6.1961 | 140 | 50.9155 | +44.7194 |
| arm 3 | 3e-4 | 5,444 | 6.2562 | 140 | 31.6450 | +25.3888 |
| **probe** | **3e-5** | **800** | **5.8814** | **570** | **6.1708** | **+0.2894** |
| **re-run** | **3e-5** | **5,444** | **5.8233** | **570** | **6.8958** | **+1.0725** |

The probe and the re-run are the **same architecture, the same six datasets,
the same mix, the same seed, the same learning rate**. They have the **same
minimum, at the same step — 570**. And then the probe **stopped**, sitting
**+0.289 nats above its own minimum**, oscillating in a band, and it **never
came back down**. The re-run continued from exactly there and climbed: +0.5 at
step 1,070, +1.0 at step 1,480, guard fired at 1,530.

> **The probe was ~1.9× too short to reach the failure it was meant to exclude,
> and the oscillating band it stopped in was the precursor to the climb.**

**THE THREE COMPOUND FAILURES**

1. **The probe's length was justified by convenience, not by the failure's
   timescale.** 800 steps was chosen because it finished in 36 minutes. The
   failure it was meant to exclude took 1,530 steps to show itself. Nothing in
   the design said "run long enough to see the thing you are excluding."
2. **The probe's endpoint was checked; its SHAPE was not.** The endpoint said
   "6.1708, not diverged." But the probe's own minimum was 5.8814 — the
   endpoint was **+0.289 above its own running minimum** and had never come
   back. *A probe that ends "not diverged yet" has measured nothing about
   stability unless it also ends **at or below its own running minimum**.*
3. **The caveat was on the page and the conclusion ignored it.** The document
   already said, in its own words, *"800 steps is not 5,444 … the re-runs are
   therefore the real test"* — and then, one section later, answered the
   question the probe could not answer and listed the probe as a control for
   stability. **When a document contains a caveat and a conclusion that
   disagree, the document is inconsistent, and an inconsistent document must
   not carry a verdict.**

**THE CHECK:** a probe's length is justified by the failure's timescale, and
its result is judged by its **shape**, not only its endpoint. Ask of every
probe: *does this end at or below its own running minimum?* and *how long did
the thing I am excluding actually take?* And when a document contains both a
caveat and a conclusion, **the conclusion waits for the test the caveat
names**.

**THE GENERALISATION — this is the part that transfers.** The failure was not
"a short probe". It was **a cheap thing that was trusted past what it could
support**. A cheap probe is a *sampling* of the expensive thing, and a sample
of a rare event is usually uninformative about it. The same pattern appeared
twice more in the same project: a **diagnostic** fed the wrong token ids and
reported a uniform 10.07-nat loss with NaNs (it was measuring a different
function), and a **gate** measured a random-init model on random noise and
certified a bound of 200 that the real trajectory never came within 20 of.
Both were cheap, both were confident, both were wrong, and both were believed.

> **A cheap measurement is not a weaker version of an expensive one. It is a
> different measurement, and it can be wrong in ways the expensive one never
> is. Its job is to *earn* the expensive run, not to replace its verdict.**

### 1.15 Your local copy of a published artefact can drift from the published one

The cheapest experiment in this project produced the most confidently wrong
result, and it was wrong because of a **tokenizer**.

The corpus had been built by a Kaggle kernel and published to six public
datasets. Each dataset ships its own `tokenizer-32k-digit.json`. Later, the
same corpus was rebuilt **locally** — and the rebuild used a **different
tokenizer**. Three tokenizers existed on one machine:

| artefact | sha256 | size |
|---|---|---|
| **published** `corpus-v3-*-data/tokenizer-32k-digit.json` | `73472b5c…` | 2,251,219 B |
| **local** `data/v3/tokenizer-32k-digit.json` | `80dcf7e3…` | 2,256,279 B |
| **local** `tokenizer-32k.json` | `f88ac0a9…` | 2,260,713 B |

The published shards were also **different files** from the local ones, and the
published `python` shard **did not exist locally at all**.

A probe fed the local token ids to a model that had learned the published id
space, and reported: a uniform **~10.07 nats** on four of five sources, **NaN**
on three slices, and a degenerate generation (`' c c c c…'`). Read at face
value, that says the model had degenerated — and it pointed the next expensive
run straight at the architecture, which is exactly where the previous wrong
answer had pointed.

**What caught it was arithmetic that could not be fudged.** The checkpoint
carried its **own embedded training loss** (6.1354 nats) and the kernel log
carried the **mix weights** (fineweb 0.4555, python 0.1139, wikipedia 0.1139,
instructions 0.0621, stories 0.1139, drills 0.1408). The measured per-source
losses **could not average to 6.14** — solving for the missing `python` source
gives **−28 nats**. A loss cannot be negative. So one of the two numbers was
wrong, and the probe had no way to say which.

After re-pointing at the published shards, the same model measured **7.33** on
fineweb instead of 10.07, the NaNs vanished, and the mix-weighted probe loss
landed on the checkpoint's own loss to **+0.29 / +0.02 / +0.13 nats**.

> **A directory name is not a content hash. A local rebuild is not the
> published artefact. A `meta.json` that says "v3" is not evidence of
> identity.**

**THE CHECK:** point a diagnostic at **the artefact the experiment actually
consumed**, and make the diagnostic **validate itself against a number the
artefact already contains** before its output is allowed to mean anything. The
checkpoint's embedded loss did exactly that, and it is the only reason the
drift was caught before it cost a GPU run. This is §1.1 (*check the artefact,
not the report*) with the accent on **which** artefact: "the real one" is not
a single thing.

### 1.16 A gate's scope must cover the conditions in which the failure occurs

The project had a gate that asserted the retention state's norm stays below
**200**. It passed, always, on every machine, on every run. The divergence it
was supposed to catch happened anyway.

Read the gate's own method: it replayed **10,000 recurrent steps** through
**one retention layer** of a **randomly initialised** model, driven by
**random noise**. Two mismatches, both fatal:

- **the model** was untrained, so it never had the trained model's gates and
  write magnitudes;
- **the input** was noise, so the state's growth was measured under a
  distribution where growth does not happen.

The measured scope was then varied, one factor at a time:

| condition | max\|S\| | gate verdict |
|---|---|---|
| random-init + random noise (**the gate's scope**) | 4.776 | PASS |
| trained + random noise | 4.806 | PASS |
| trained + real activations | 8.476 | PASS |
| random-init + real activations | 11.150 | PASS |

All four pass — and the largest value anywhere in the investigation was
**19.5**, against a bound of 200. The gate was not merely measuring the wrong
thing. **The quantity it bounds was never near the bound.**

> **A gate that measures the wrong thing is worse than no gate, because it is
> trusted.** A failing gate stops the work; a passing gate that guards the
> wrong condition is *silence*, and silence is read as safety.

**THE CHECK:** for every gate, write down its **scope** — the model state, the
input distribution, and the scale — and then check that the scope covers the
conditions in which the failure actually occurs. When a failure slips past a
gate that "should have caught it", the question is not "why did the gate not
fire" but **"what was the gate actually measuring?"** And put the scope on the
gate itself, so the next reader cannot mistake it for more than it is.

### 1.17 A tool that prints a credential error is not evidence about the credential

The Kaggle CLI refused **every** command with *"Authentication required to call
the Kaggle API"*, and its debug log said *"Ignoring invalid/expired access
token"*. The obvious conclusion — *the token is dead, mint a new one* — was
**wrong**. The token was live:

```
POST /api/v1/oauth2/introspect   ->  HTTP 200
{"username":"karthikeyanv2k", ..., "scope":"resources.admin:*"}
```

The response **omits the `active` field**, and the client's own code reads

```python
# kaggle/api/kaggle_api_extended.py:1610
if not response.active or not response.username:
    return None
```

`IntrospectTokenResponse.__init__` sets `self._active = False`
(`kagglesdk/security/types/oauth_service.py:379`), so **a missing field is
indistinguishable from an inactive token**.

Two measurements settled it, and neither was about the token:

- **a sibling endpoint accepted the same credential with the same headers** —
  `GET /api/v1/datasets/list` → **HTTP 200**, same token, same
  `Authorization: Bearer`, same host, same minute;
- **the banner is ambiguous by construction** — `kaggle/cli.py:88-90` prints the
  *same* "Authentication required" help text when `authenticate()` gives up
  **and** when a request comes back 401.

The second half of the fault was independent of the credential altogether:
`GET /api/v1/kernels/list` returns **401** for `Bearer`, `X-Kaggle-Authorization`,
HTTP Basic, and both together, while `/api/v1/datasets/list` returns **200** for
all four. The internal services say so plainly — `GetKernel` → **403
`Permission 'kernels.get' was denied`**, `GetKernelStatus` → **403
`Permission 'kernelSessions.get' was denied`**.

> **A tool that prints a credential error is not evidence about the credential.**
> Calibrate a diagnostic against a known-good signal on the same host, with the
> same credential and the same headers, before believing it. And when one endpoint
> family refuses you, ask whether the refusal is about *you* or about *that
> family*.

**THE CHECK:** before telling anyone to rotate a credential, run **one** request
that the credential should be *known* to satisfy, and print the **real status
code** — not the tool's paraphrase of it. And record what you can then honestly
say: "kernel status cannot be read from this machine" is a fact; "nothing is
running" is a different fact that this tool cannot establish.

---

## 2. Module 2 — Measurement discipline

### 2.1 A target is a contract, and both sides must be measured in the same unit

The deltakeep corpus had a target of 11,500,000 instruction tokens and
produced 6,403,366. The obvious conclusion — *the source is too small* — was
**false**. Two independent accounting errors were behind it:

- **The per-source budgets were independent.** Each source received
  `share × want_tokens`, and a source that ran out of data left its budget
  **unspent and lost**. The yield was therefore **not monotonic in the
  target**: a 180M target produced 12,420,034 tokens and an 11.5M target
  produced only 7,255,471 — *less*.
- **The two sides of the target were measured in different units.** The
  collection counted *raw* tokens; the shards hold *written* ones, because
  `fit_pair` trims an over-long pair's prompt to fit the 1024-token window
  and drops a pair whose completion alone cannot fit. Measured: 7,255,471 raw
  vs 6,403,366 written — a **12% over-estimate**.

> **A yield that *falls* when the target falls is an accounting bug, not a
> data limit.**

**THE CHECK:** before concluding that a source is too small, measure what it
actually yields and check that the number is **monotonic in the target**.
Count with the same function that writes the artefact. (Fixed: 6,403,366 →
**11,278,736** tokens, and the build now passes all ten gates.)

### 2.2 Measure the failure at the granularity it occurs

The sentence-level loop metric said 0.30 ("not looped") for a completion
that plainly repeated a three-sentence unit — because the splitter broke the
unit at `"A.D."`. The failure is **phrase-level**, so the word-level 8-gram
metric (`copy8`) was registered as the primary one (amendment A2, filed
before any arm ran).

**THE CHECK:** audit every metric against real *failing* outputs before
trusting it. A metric that cannot see the failure cannot certify a fix.

### 2.3 Verify that an intervention can fire

A sentence-level loop breaker produced output **byte-identical** to plain
greedy on every prompt (all deltas exactly 0.000). It was not a null
result; it was an intervention that could never trigger, because the failure
was phrase-level. A null and a no-op must be distinguishable.

**THE CHECK:** before believing a null, check that the mechanism was able to
act. The P6 experiment's G5 does exactly this: it asks whether the model's
probability of the copied token moved (0.836 → **0.0138**). Without G5, G1's
pass would have been ambiguous between "the penalty worked" and "the penalty
was measured on the wrong thing".

### 2.4 Calibrate against the distribution where the failure lives

The λ ladder was first calibrated on repeated contexts in *natural* text
(p(target) = 0.836, runner-up 0.069). The failure happens in the model's
*own* output, where p(target) has median **0.953** and the copy is the argmax
**100%** of the time. The dose needed there is ~4× higher. This one
measurement changed the whole design before any GPU hour was spent.

**THE CHECK:** before tuning a knob, measure the knob's environment *where
the failure actually is*.

### 2.5 A control must run the same code path

The P6 control arm originally skipped mask construction entirely, so the
preregistration's "identical code path" claim was literally false and the
control's log carried no diagnostic. The fix: build the shared machinery for
**every** arm, even where it has no effect. That is what makes the strongest
control statement in this project possible:

> **A0's copy-position sequence is a byte-identical *prefix* of A1's and
> A2's** (all 58 logged steps: A0 6,309 hits == A1's first 58 lines == A2's
> first 58 lines).

That proves the treatment and the control saw the same positions, in the
same order, on the same data — a stronger statement than "the log says the
mask was built".

**THE CHECK:** build controls that can be compared at the **sequence** level,
not only in the summary.

### 2.6 Never let evaluation consume the training stream

Drawing validation windows from the training RNG makes the training data
depend on the evaluation schedule, so an early-truncated arm trains on
different windows than its peers — and nothing errors.

**THE CHECK:** separate RNGs, always. Verify that a truncated arm and a full
arm saw the same data.

### 2.7 A truncated control makes a quality gate read the wrong direction

The P6 control ran 1,452 of the registered 2,000 steps. It was the **first
arm in the session**, paid the cold-cache cost for the 4 GB corpus
(**4,524 tok/s** at step 25, against 17,334 / 17,432 / 17,549 for the three
arms that followed), and hit the `--max_minutes 95` wall-clock guard.

Two consequences, both of which had to be reported rather than smoothed over:

- **G2's failure is conservative.** A0 was cut off while still improving, so
  its val loss is an *overestimate* and the registered penalty cost of
  **+0.061 nats** is a *lower bound*. At **matched steps** — same evaluator,
  same data, same seed — the penalty costs **+0.135 nats at step 1,000** and
  +0.162 at step 500. That is 2.7–3.2× the materiality threshold, not 1.2×.
- **G4's failure voids exactly one claim, and it is the tempting one.** The
  control drifted toward *more* looping (55.0% vs craft's 35.0%), so A1's
  advantage is **overstated** — and by G4's own registered wording, **no
  claim of the form "A1 is better than the craft checkpoint" may be made.**
  That claim was never needed; the registered verdict is about A1 vs A0.

**THE CHECK:** budget by **steps**, not by wall-clock. If a wall-clock guard
is unavoidable, run a throwaway warm-up arm before the confirmatory pair, or
randomise the arm order and re-register. And when an arm is truncated,
**compare at a matched step** and report both numbers.

### 2.8 The small measurement traps that cost real time

| trap | what happened |
|---|---|
| **Wrong axis** | A logits tensor is `(B, 1, V)`. `out[0, t]` indexes the *time* axis; it raises `IndexError` for token ids ≥ 1 and silently does nothing for token id 0. Always `out[..., t]`. This killed three decoder-sweep strategies. |
| **Broadcasting is not broadcasting** | `(T-1,)` against `(T-1, 1)` makes a `(T-1, T-1)` matrix, and then `.mean()` averages the wrong axis. One metric reported "the model copies 0.5% of the time" when the truth was **94%**. |
| **Keep the graph** | Accumulating a loss in a Python float detaches it. The symptom is `'float' object has no attribute 'backward'` — a crash after the run has started. |
| **Mask/target alignment** | A repeat mask built from `x` (block_size tokens) instead of the full window (block_size + 1) is one position short; an end-position mask instead of an inclusive one is off by two. The project's own first "correct" hand-check was wrong, and the selftest caught it. |
| **Truncated pipes** | `... | Select-Object -First N` closes the pipe, so the CLI exits `rc=1` while the output is fine. Never trust an exit code that came from a truncated pipe. |
| **CLI progress bars** | The Kaggle CLI's progress bar is not valid cp1252 → `UnicodeDecodeError` in the reader thread. Read with `encoding="utf-8", errors="replace"`. |
| **Redirected JSON** | `kaggle datasets files --format json` writes **UTF-16** (BOM `0xff`) when redirected — read with `encoding="utf-16"`. PowerShell's `>` redirection writes UTF-16 too: `gh api … --jq .body > LICENSE` produced a binary blob. |
| **The banner breaks JSON parsers** | The Kaggle banner `[kag] account …` starts with `[` — a parser that looks for the first `[` finds the banner. Find the array at the **start of a line** and use `raw_decode`. |
| **The CLI prints the verdict first** | `kaggle datasets create` prints human messages **first** and the progress bar **last**, so `out.strip()[-800:]` hides the verdict. Read the head, not the tail. |
| **`datasets metadata` downloads** | It writes `dataset-metadata.json` into the **current directory** and prints no metadata. Run it in a temp directory. |
| **Index lag** | Kaggle's dataset index lags kernel status by minutes. `COMPLETE` + "dataset not visible yet" is normal for a few minutes; do not re-push. |
| **`create` on an existing slug** | `datasets create` on an existing slug is a **silent no-op** (rc=0). Use `datasets version`. |
| **`datasets delete` takes a positional** | `datasets delete <owner>/<slug> --yes`, not `-d`. |
| **Public is a one-way door** | A public dataset **cannot** be changed back to private. |

---

## 3. Module 3 — Names, addresses and namespaces

> **A name is an address, and an address is only useful if it is the one the
> server will use.** Ask the server what it created; do not assume the field
> you wrote is the field it read.

### 3.1 Kaggle has two namespaces and one title space

- A dataset and a notebook **cannot own the same slug**.
- A dataset's **title** must be unique across datasets **and notebooks**, and
  Kaggle reports a *slug* collision as a *title* collision.
- Kaggle **derives the slug from the title** and silently ignores the `id`
  field. The P6 kernel declared `id: …/p6-ul`; Kaggle created
  `…/p6-anti-repetition-penalty`. Every subsequent command that named the
  declared slug addressed nothing.

**THE CHECK:** after every create, **ask the server what it created** and use
*that* name for everything downstream.

### 3.2 Show the whole tree when a search fails

The second P6 push died on `assert tok_hits` and the log said only
`mounts: /kaggle/input/datasets` — not enough to tell *why*. The fixed cell
prints every file under the mount root with its size, so the next failure of
this kind is diagnosable from the log alone.

### 3.3 The layout the server actually produces

The P6 corpus dataset had to be uploaded with `--dir-mode zip`, which
**flattens** the staging folder. The files therefore live at the dataset's
**root**, not under `pretrain_data/`. Two 3 GB uploads were spent before
this was read off the remote file list.

**THE CHECK:** after an upload, read the **remote** file list. Never assume a
local directory structure survived the transfer.

---

## 4. Module 4 — Secrets, publication, and the delete/recreate doctrine

### 4.1 A secret that has ever been committed must be treated as published

Three live Kaggle API tokens were found committed in the deltakeep
repository, inside `parked/` — a directory that was "not part of the
project". Deleting the line is not a fix; **rotating the credential** is.

**⚠ CORRECTION (2026-11-30): they were redacted from the history, but they
were never revoked. All three are still live.** The revocation tool could not
authenticate (the CLI bug in §1.17), so **the revoke request was never
sent**; and the verification used the same broken authentication, so it
reported "revoked" — including for the owner's own token, which is known to
be live. A check that agrees only with itself is not a check. The
revocation route itself now answers **HTTP 401 "Unauthorized access"** from
this machine, with either credential, so the only way left is the browser:
<https://www.kaggle.com/settings/account>.

The endpoint that *was* found, and the shape it wants:

```
POST https://www.kaggle.com/api/v1/tokens/revoke
{"token": "<value>"}
```

Verified by a **fresh process** failing to authenticate. (The SDK's
`expire_api_token` uses the wrong, service-style URL and 404s; there is **no
endpoint for minting** a token — that requires a browser.)

**THE CHECK:** rotate, then verify with a **brand-new process** — and make
sure the checker's oracle is one that can also report **alive**. A fresh
process is necessary but not sufficient: if the checker asks a *broken* client
whether the credential works, it reports "revoked" for everything, including
credentials that are working perfectly. The oracle here is
`GET /api/v1/datasets/list` with the token as a bearer — the same call that
proves a live token. See `runs/_diag_kaggle_token_liveness.py`.

**THE SECOND CHECK:** before believing that a remediation ran, confirm that the
request was actually **sent**. The revocation script exited at
`KaggleApi().authenticate()` — an exception, not a failed HTTP call — and
nothing in the output said so. A tool that dies before the write has not
written.

### 4.2 An archive is still part of the repository

`parked/` held 290 archived files (17 MB) including a full session
transcript. It was untracked in the working tree — but it had been
**committed**, so it was in the history and on the remote, carrying live
credentials.

**THE CHECK:** scan the **whole repository** for secrets — the working tree,
**every commit**, every other ref, and untracked directories. `deltakeep`'s
`scripts/publish_gate.py` does exactly this, with 8 credential patterns plus
known literals, and it caught four *real* problems in files that had been
written minutes earlier.

### 4.3 A force-push replaces the ref; it does not remove the objects

After rewriting the history to redact third-party usernames, the
pre-redaction commit `f80fe70…` was **still anonymously fetchable by SHA**
from the public repository — and was still served from
`raw.githubusercontent.com` (cached for 300 s) after the force-push.

The only reliable fix was to **delete and re-create the repository**, so its
object store never contained the old blobs. The old repositories survive as
`df_lite_pre_redaction` and `deltakeep_pre_redaction` (both **private**),
with the clean history pushed over them, so the orphans are unreachable
anonymously and are prunable by GitHub's garbage collector.

**THE CHECK:** after any history rewrite, verify by **anonymous clone with
credentials disabled** — `git -c credential.helper= GIT_TERMINAL_PROMPT=0
GIT_ASKPASS=<always-fail script>` — and then try to fetch the known-bad
commit **by SHA**. If the SHA is still reachable, the rewrite did not work.

### 4.4 The one-way doors

- **A public dataset cannot be made private again.** We had to flip all
  seven df_lite datasets and all six deltakeep corpus datasets to public.
- **`gh repo delete` needs a `delete_repo` scope** we do not have. Renaming
  the old repository aside and creating a fresh one is the workaround.
- **A revoked Kaggle token cannot be un-revoked**, and a new one can only be
  minted in a browser.

### 4.5 What was actually left undone, and why it is not hidden

The author's own Kaggle token was committed before the incident and **was
deliberately not revoked**, because the running pipeline authenticates with
it on every poll and no replacement can be minted without the web UI. It is
the single outstanding human step, recorded in `SECURITY.md` §4c and in the
family letter. The two family tokens were believed to be revoked and are
**not** — they are live, and each owner must delete theirs in the browser
(the API refuses the revoke from here). None of them is needed for anything.

---

## 5. Module 5 — The machine is not your machine

### 5.1 The same command can be portable in the source and broken in the environment

The deltakeep pretrain kernel called the Kaggle CLI as
`[sys.executable, "-m", "kaggle", …]`. On the laptop that works (kaggle
2.2.5 has a `__main__`). On the Kaggle image, `sys.executable` is
`/usr/bin/python3` with kaggle **2.0.2**, which has **no `__main__`**:

```
/usr/bin/python3: No module named kaggle.__main__; 'kaggle' is a package and
cannot be directly executed
```

All three arms staged a 1.14 GB checkpoint and then failed to upload it.
The six **corpus** kernels do it right — they pip-upgrade kaggle and then
call the `kaggle` **console script** by name — which is exactly why all six
corpus datasets exist and no checkpoint dataset does.

**THE CHECK:** resolve the invocation **at run time, in the environment that
will run it**, and verify it before the expensive part:

```python
for cand in ([shutil.which("kaggle")], [sys.executable, "-m", "kaggle"]):
    if subprocess.run([*cand, "--version"]).returncode == 0:
        KAG_CLI = cand; break
else:
    raise SystemExit("no usable Kaggle CLI invocation")
```

This is now a **fail-fast gate (G0k)** that costs twenty seconds instead of
four GPU-hours, and it has a negative control: a candidate that always exits
non-zero is not chosen, and if every candidate is broken the resolution
reports `NONE` so the gate can fail.

### 5.2 `torchrun` is broken on the Kaggle image

Its child command resolved to the interpreter binary and died with an
ELF/SyntaxError. The fix: launch two processes with explicit `RANK`,
`WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` and `CUDA_VISIBLE_DEVICES`.

### 5.3 The divergence guard, as a worked example

The guard that now stops a diverged run early is a good template for any
"did this go wrong?" check:

- **Two independent clauses**, each requiring three consecutive logged
  windows: (A) the loss is >1.0 nat above the run's own best value; (B) the
  loss is worse than uniform by >1.0 nat.
- **The clauses must stay independent.** The first version folded them into
  `max(best + 1.0, ln(V) + 1.0)`, which silently masked clause A whenever
  the vocabulary was large (for 16,384 tokens the floor is 10.70 nats, so a
  healthy run at 4.0 nats could never trip A) **and** could never catch the
  bad-from-the-start case (the running minimum of a bad-from-the-start run
  *is* the bad value, so the threshold rises with it). The synthetic edge
  cases caught this — which is the entire reason the edge cases exist.
- **Calibrate against real runs on both sides.** The positive control is the
  three real diverged arms (all three fire, at step 270/280/290 of 5,444 —
  **5% of the run**, instead of four GPU-hours of waste). The negative
  control is df_lite's real healthy 45,000-step P4 craft run and its 44M
  base run (neither fires; the healthy run's worst excursion above its own
  running minimum is **0.53 nats** against a 1.00 threshold).

### 5.4 Cost discipline on the family laptop

- **No GPU work on the laptop**, ever. CPU evaluation is fine.
- Background CPU jobs run with **2 threads** and `os.nice(5)`, and write
  incrementally, so the machine stays usable for the humans who live on it.
- Everything is **incrementally written**, so a crash never costs more than
  the last checkpoint.

---

## 6. Module 6 — The science

### 6.1 P4 — capacity at a fixed token budget

Two models, identical corpus, identical **1.47456B tokens**, differing only
in size and in warmup length.

| prediction | measured | threshold | verdict |
|---|---|---|---|
| V1 val loss | craft 3.2787, base 3.5340, **Δ −0.2553** | craft ≤ 3.35, Δ ≤ −0.15 | PASS |
| V2 DDP speedup | **1.944×**, 21,270 tok/s, 19.3 h projected | ≥ 1.6×, ≤ 22 h | PASS |
| V3 resume continuity | registered 100-step jump **+0.0170** nats | ≤ 0.05 | PASS |
| V4 stop fix | **0 / 3,200** newlines (0.000%, Wilson [0.000%, 0.120%]) | ≤ 1% | PASS |

The sign of the loss gap is stable across **44 of 45** common evaluations, and
its magnitude **grows** across the budget rather than closing. Cost: 20.94
GPU-h.

### 6.2 P5 — the induction circuit was already there

The white-box read (C1–C6, all PASS, **0 GPU-h**, CPU float32) found:

- The 44M base model's best induction head is **stronger** than the 126M
  craft model's best (base L9H0 excess **0.848** > craft L6H6 **0.826**).
- Craft has **19** heads with excess ≥ 0.10; base has **5**.
- The mechanism is **causal**: ablating the top heads removes **71.1%** of
  the gain; a placebo ablation removes **1.0%**.
- The headline is a **negative result about emergence**: at this budget,
  scale bought head count, not mechanism.

### 6.3 P6a — repetition is an argmax attractor

The decoder sweep (13 strategies × 20 prompts × 150 tokens, craft and base,
0 GPU-h):

| decoder | loops | copy4 | copy8 | distinct-2 | longest repeated phrase |
|---|---|---|---|---|---|
| greedy | **30.0%** | 0.707 | **0.660** | 0.249 | 37.1 words |
| **temp 0.8 + top-k 50** | **0.0%** | 0.032 | **0.002** | **0.892** | 4.6 words |
| **temp 1.0** | **0.0%** | 0.001 | **0.000** | **0.985** | 1.9 words |
| top-p 0.9, temp 1.0 | 0.0% | 0.014 | 0.002 | 0.943 | — |
| no-repeat-8gram + greedy (deterministic) | 0.0% | 0.306 | 0.064 | 0.488 | 9.4 words |
| sentence-level loop breaker | 30.0% | 0.707 | 0.660 | 0.249 | 37.1 words |

**Recommendation: temperature 1.0 with top-k 50, or top-p 0.9.** The loops go
to zero, the self-copy rate goes to ~0, diversity doubles, the induction
circuit stays intact, and the quality cost is exactly zero.

**For factual use prefer temp 0.8 + top-k 50** — pure temperature 1.0 raises
the factual-nonsense rate for a 126M model. **If you need determinism**,
`no_repeat_8gram` is the only deterministic option that moves the needle,
and it is a *partial* fix (16 of 20 completions still contain a repeated
*word* 8-gram) because the ban works on **token** 8-grams while the metric
counts **word** 8-grams.

### 6.4 P6 — the training-side counterfactual, and what it cost

Four arms from the same craft checkpoint, same windows in the same order,
same schedule (2,000 steps, lr 6e-5, warmup 50, batch 8 × accum 2), only the
penalty differs.

| arm | λ | k | copy8 | loop rate | longest repeat | distinct-2 | val loss | circuit acc1 | causal drop |
|---|---|---|---|---|---|---|---|---|---|
| craft | — | — | 0.746 | 35.0% | 40.0 w | 0.189 | 3.2787 | 0.6551 | 71.11% |
| A0 (control) | 0 | 8 | 0.786 | 55.0% | 39.6 w | 0.160 | 3.2754 | 0.6736 | 69.49% |
| **A1 (primary)** | 16 | 8 | **0.040** | **0.0%** | **10.6 w** | 0.593 | **3.3362** | **0.0404** | **−5.97%** |
| A2 | 64 | 8 | 0.085 | 0.0% | 15.1 w | 0.562 | 3.3625 | 0.0340 | −9.97% |
| A3 | 64 | 16 | 0.119 | 0.0% | 12.2 w | 0.546 | 3.4486 | 0.0931 | −24.96% |

**Gates:** G0 FAIL, G1 **PASS**, G2 FAIL, G3 FAIL, G4 FAIL, G5 **PASS**.
The registered interpretation table selected the row **G1 PASS / G3 FAIL**:

> *The loop and the copy are the same circuit at this scale: you can have one
> without the other. The decoding fix is the answer. The training-side route
> would need a different mechanism — exposure to the model's own generations,
> or a decode-time intervention on the circuit itself — and this experiment
> says **not to try more lambda/k values**.*

> #### ⚠ The first sentence of that quote is WITHDRAWN by P7 (§6.5). The second
> ("the decoding fix is the answer") stands, and is reinforced.

Both halves are measured:

- **The dose ladder confirms "not more lambda/k".** A1 (λ = 16) has the
  *lowest* copy8 **and** the *lowest* val loss. Quadrupling λ made both
  worse; so did moving the mask to k = 16.
- **The mechanism check confirms "same circuit".** G5 passes: p(target) at
  copy positions fell 0.836 → **0.0138**. And in A1 the top-3-head ablation
  gain (2.9939) is *larger* than the un-ablated gain (2.8254) and
  indistinguishable from the placebo (2.8447): **no head is left that
  carries the effect.**

**What the run cannot support**, stated explicitly: that A1 is better than
the craft checkpoint (voided by G4's own wording); that the penalty is free
(G2); that A1 is "the same model, less repetitive" (G3); anything about A1
vs a *completed* A0 (the registered stopping rule forbids re-training an arm
after a result exists).

**Cost:** 4 arms, ~4.6 h of training inside a ~14.4 h Kaggle session. Reads:
0 GPU-h.

### 6.5 P7 — the direct test, and the correction

**0 GPU-h.** No training, no weight change, no penalty. The induction heads'
attention rows are zeroed **at decode time**, and the loop is measured again.
11 arms on one checkpoint.

| arm | loop | copy8 | Δ copy8 | 95% CI | worse |
|---|---|---|---|---|---|
| C0 control | 35.0% | 0.746 | — | — | — |
| **C1b unconditional top-3 (PRIMARY)** | **60.0%** | 0.707 | **−0.039** | **[−0.176, +0.092]** | **9/20** |
| C1c unconditional top-8 | 50.0% | 0.553 | −0.193 | [−0.337, −0.048] | 4/20 |
| **C2c conditional top-8** | **30.0%** | 0.553 | **−0.193** | **[−0.285, −0.113]** | **0/20** |
| C3b placebo, 3 random heads | 50.0% | 0.689 | −0.057 | [−0.118, +0.013] | 4/20 |
| R1 `no_repeat_4gram` | **0.0%** | **0.004** | **−0.742** | **[−0.806, −0.671]** | 0/20 |

**Gates:** G0 **PASS** (selftest 32/32; the renderer's own selftest, 16/16,
proves this gate *can* fail; the log carries a **staleness marker** — the
sha256 of every exercised file — so a stale log fails G0 instead of
certifying it; the control is byte-identical to P6's published baseline on
20/20 prompts), G1 **FAIL**, G2 **PASS**, G3 **PASS**, G4 **PASS** (identical
to the control up to the first trigger step on 20/20 prompts, for every
conditional arm), G5 **PASS** (p(target) at the k = 8 copy positions of
natural text fell **0.836 → 0.427**, below the registered 0.50 threshold; the
greedy-is-copy rate fell 0.942 → 0.628).

**G3:** the top-3 set removes **71.1%** of the induction gain (exactly P5's
number); the placebo removes 3.0%.

**G5 is what makes this a clean falsification rather than a shrug.** The
intervention *did* take effect on the model's distribution — the copied token's
probability halved — and the circuit *was* gone. **This is not "the
intervention was too weak." The intervention did exactly what it was designed
to do, and the loop survived it.**

**The verdict, from the registered interpretation table:** G1 FAIL / G3 PASS /
G2 PASS → **P6's central claim is WRONG and must be corrected in public.**

**What it means:** the circuit was demonstrably gone, the placebo was
demonstrably intact, and the loop **did not break** — the sentence-level loop
rate went *up*. Removing the induction circuit does not remove the attractor;
it changes which attractor the trajectory falls into. Sometimes luckily
(prompt 15: *"a protein called an enzyme called an enzyme called an enzyme"*
became *"…how cells respond to stress and how cells respond to stress"*) and
sometimes not (prompt 18: *"scoring five goals and scoring five assists"*
became *"I need to get back into my routine. And I feel like I need to get back
into my routine. And I feel like I need to get back into my routine."*).

**The correction:** ~~the loop and the copy are the same circuit~~ →
**the repetition is a generic argmax attractor, and the induction circuit is
one route into it, not the mechanism of it.**

**The salvage, and it is a real one:** the *conditional* arm — the one that only
ablates once the model's own output has already repeated 8 tokens — never made
a completion worse (0/20), brought the loop rate *down*, and reached copy8
−0.193 [−0.285, −0.113]. It is a surgical, deterministic, quality-preserving
nudge. It is still 3.8× worse than four lines of decoder logic, so it is not
the recommendation — **the decoding fix is still the answer** — but it is the
one to remember.

**Cost:** 11 CPU arms, ~0 GPU-h, ~50 minutes of laptop CPU.

---

### 6.6 The second project — a paradox resolved by reconstruction, not by argument

This one is worth a module of its own because the **method** transfers, even
though the model does not. It is in the other repository
(`deltakeep`, `docs/PRETRAIN_DIVERGENCE.md` §3.5–§3.6); the short version:

A 94.9M-parameter model trained from scratch on a 807M-token corpus
**diverged**: its held-out loss *rose* from step 1000 to step 1500. Ten
candidate causes were ruled out by measurement, one at a time — the corpus
(independently verified: 12/12 shards byte-identical, 40 leak probes), the
hardware, the seed, the learning rate, the step size, any single destructive
step, the retention state, the "flat direction" hypothesis, the
"noise-dominated gradient" hypothesis, and the "replayed batch" explanation.

Then a contradiction appeared that no amount of argument could settle:

- the **trajectory's loss rises**;
- but one real AdamW step from each checkpoint, on a fixed batch, **lowers**
  the held-out loss by ~0.05 nats.

If every step really lowered the loss by that much, 250 steps would lower it
by ~12 nats. It cannot rise. So the trajectory's real steps are **not** the
steps that were measured.

**The resolution was reconstruction, not argument.** The trainer's data
policy was seeded and deterministic, so the trainer's **exact** next batch
could be *replayed* rather than approximated — the real step recomputed with
the checkpoint's own optimiser state, its own schedule and its own clipping,
and the held-out loss measured before and after. **0 GPU-hours.**

The answer was **Case A**, chosen by code from four cases **registered before
the arms ran**: the trainer's own next step is **downhill at every
checkpoint**, exactly like the fixed batch. **The data policy is
exonerated**; the rise comes from the *accumulation*.

And the best evidence was the control arm: **wiping the stored momentum made
the step more downhill at 3 of 3 checkpoints.** That is the
momentum-versus-gradient direction gap seen as a *consequence* — the momentum
carries the trajectory in a direction the current gradient does not endorse,
and that carry-over is what turns a locally-good step into a globally-rising
trajectory.

**Three things to carry away:**

1. **A paradox is not settled by an argument. Settle it by reconstructing the
   thing that actually happened.** Replay the real input, recompute the real
   step, and measure. The contradiction had been sitting in plain sight for
   days, and no amount of reasoning about it would have found it.
2. **Register the interpretation before the arms run, and compute it.** The
   four cases were written down first and implemented as code; the verdict is
   read out of the artefact, so it cannot be edited into a conclusion
   afterwards.
3. **The probe's first run failed its own gate — and that failure was the
   most valuable result in the project.** PyTorch's
   `Optimizer.load_state_dict` keeps the saved state **tensors by
   reference**, and `opt.step()` mutates them **in place**, so every arm that
   loaded the same checkpoint's optimiser state advanced a **shared**
   momentum; the arm that zeroed the momentum destroyed it for the arm after
   it. Every check *inside* each probe agreed with itself. Only the check
   against an **independent** measurement could see that both probes were
   wrong in the same way. *An internal consistency check is not a correctness
   check.*

**And a fourth probe answered the question the third one had missed.**

The decomposition that killed the "flat direction" hypothesis had measured
where the parameters **move** — the drift chord, whose largest carrier is the
MLP at 96.5%. But the chord is not what moves the model; the **momentum** is.
So the next probe took the checkpoint's **own** stored optimiser state
(`m`, `v`), formed the displacement one optimiser step would actually make,
and split it into **disjoint per-group pieces** — embedding, retention,
attention, MLP, norms — and measured the held-out loss after each piece
alone.

**`retention` led at every checkpoint** (43.1%, 48.4%, 60.6% of the
momentum's *uphill* effect), with its absolute contribution growing. The
registered 60% threshold was met at only one of three checkpoints, so the
classification was **`DIFFUSE`** — spread, with a clear leader. All four
gates passed at all three checkpoints, including the cross-artefact gate
(|diff| **0.000000**). 0 GPU-hours.

**And the two decompositions disagreed — which turned out to be the
teaching, not a contradiction.** They are *different measurements*: the
chord moves the full 250-step displacement on the mix-weighted loss at one
base point and its per-group rows are **counterfactuals that do not sum to
100%**; the carrier moves one step's momentum on the fineweb-EVAL loss at
three base points and its rows are a **partition** of disjoint coordinate
sets. A group's parameters can carry most of the beneficial, gradient-driven
*movement* while a different group's *momentum* carries the harmful part.
Putting them in one table without saying so would have manufactured a fake
conflict.

---

## 7. The trap catalogue

Seventy-nine rules, each earned. This is the quick-reference table; the
modules above have the stories.

### Gates and verification

1. A gate that reports success while the thing it guards is wrong is worse
   than no gate.
2. Check the artefact, not the report.
3. Prove the fix against the real artefact, exhaustively.
4. Give every gate a negative control.
5. Make staleness detectable.
6. Make the unknown case a failure.
7. A tautology is not a guard.
8. Prove the cheap thing before the expensive thing.
9. A check that cannot fail is not a check.
10. Measure the yardstick before you blame the treatment.
11. `COMPLETE` is not `SUCCESS`.
12. A checkpoint that exists is not a checkpoint that is good — gate the
    *publish* step, not just the train step.
13. **A diagnostic can lie too** — derive it from the executed operation,
    not from the intent.
14. **The selftest must exercise the runner's own construction**, not a
    look-alike of it.
15. Make the three states impossible to confuse: *omit the argument*, *pass
    `None`* and *pass a value* are three things, and an explicit sentinel
    (`_DEFAULT`) is what stops them merging.
16. **A reader is part of the gate** — handle the encoding the artefact
    actually has.
17. **A log must name the version it certifies** — carry the hash of what
    it exercised, and fail when it does not match.

### Measurement

18. A target is a contract, and both sides must be measured in the same unit.
19. Know which axis you are indexing.
20. Broadcasting is not broadcasting.
21. Keep the graph.
22. Check mask/target alignment by hand.
23. Never let evaluation consume the training stream.
24. A control must run the same code path.
25. Measure the failure at the granularity it occurs.
26. Verify that an intervention can fire.
27. Calibrate against the distribution where the failure lives.
28. A truncated control makes a quality gate read the wrong direction.
29. Order your arms so the control is not the one that pays the cold-cache
    cost.
30. Build controls that can be compared at the sequence level.
31. Every reference must carry its own sample size and error bar.

### Names and addresses

32. A slug is a namespace, and Kaggle has two of them.
33. A name is an address; ask the server what it created.
34. Show the whole tree when a search fails.

### Secrets and publication

35. A secret that has ever been committed must be treated as published —
    rotate it.
36. An archive is still part of the repository.
37. A force-push replaces the ref; it does not remove the objects.
38. Verify "anonymous" checks are actually anonymous.

### Method (the part that makes results believable)

39. Preregister before compute — including the interpretation table for
    **every** possible outcome.
40. Amend only before data; after an arm exists, thresholds do not move.
41. One-shot reads. A read is a measurement, not a selection knob.
42. Intervals, not vibes: paired bootstrap with a fixed seed, exact McNemar
    for paired binary outcomes.
43. Mechanism gates next to behavioural gates.
44. Negative results are results — publish them.
45. Correct the record in writing; do not quietly edit.
46. Do not modify the files that are the control (`model/gpt.py`,
    `eval/p5_induction.py`, `scripts/p6_report.py` are sha-pinned for
    exactly this reason).
47. **A joint claim needs a test that can kill it.** Two well-measured facts
    do not add up to a third claim neither can carry.
48. **A directory name is not a content hash.** "This folder holds another
    copy of the checkpoint" is a guess; three of the six such guesses in this
    project were wrong and would have destroyed unique artefacts.
49. **A file path is not a copy either.** `train.bin` is a HARD LINK, so
    deleting the "duplicate" freed **0 bytes**, not 3.8 GB.
50. **Write the correction down before the result, not after.** The
    preregistration sentence — *"a G1 FAIL with a healthy control means the
    earlier claim is WRONG and must be corrected in public"* — is what makes
    the correction calm instead of embarrassing.
51. **A lesson you write down is not a lesson you have applied.** The
    selftest written to carry "test the runner's own construction" was itself
    a re-implementation of it.
52. **When a gate says "no data", ask why before assuming the data is
    missing.** One question found three stacked faults.

### Cheap measurements (2026-11-30, the second project)

53. **A cheap probe can settle a question it is too short to settle.** Its
    length must be justified by the failure's timescale, and its result must
    be judged by its **shape**: a probe that ends "not diverged yet" has
    measured nothing about stability unless it also ends **at or below its
    own running minimum**.
54. **A caveat on the page does not neutralise a conclusion that ignores
    it.** When a document holds a caveat and a conclusion that disagree, the
    document is inconsistent and must not carry a verdict.
55. **Your local copy of a published artefact can drift from the published
    one.** Three tokenizers, different shard files, a missing shard — and a
    probe that reported a uniform 10.07-nat loss with NaNs because it was
    measuring a different function.
56. **A diagnostic that cannot be reconciled with the artefact is not a
    finding.** Make it validate itself against a number the artefact already
    contains before its output is allowed to mean anything.
57. **A gate's scope must cover the conditions in which the failure occurs.**
    A bound of 200 that never saw a value above 19.5, asserted by a gate
    that measured a random-init model on random noise.
58. **A slow drift with downhill individual steps is not a catastrophe.** Look
    for the geometry before you buy more gradient steps.
    > **⚠ WITHDRAWN IN PART (2026-11-30).** The first half stands and the
    > imperative stands. The word **"flat"** does not: the geometry probe was
    > run and the drift direction raises the loss **several times more** than a
    > random direction of the same length, with a **curved** surface along it.
    > It is a curved direction, not a flat one. The hypothesis was killed by its own control cell — see rule
    > 63, which is the rule that replaces it.
59. **A tied parameter can silently void a perturbation.** The output head and
    the embedding were *one tensor*. The checkpoint still carried both keys, and
    `load_state_dict` wrote the unchanged second key over the perturbed first
    one — so the group moved **nothing** and reported a rise of exactly
    `+0.0000`. The probe read that `+0.0000` as a scientific finding ("this
    group carries none of the effect") for a whole run before a check caught it.
    *A zero result in a group-decomposition probe is more often a broken
    probe than an inert group.*
60. **Count parameters the way the model does, not the way the checkpoint
    does.** `named_parameters()` returned **121** tensors; `state_dict()`
    returned **129** keys. The direction's length, every cosine and the
    random-direction control were all computed in a space where one tensor
    was counted twice — and the control was voided as well, because the random
    values drawn for the two aliases disagreed and only one survived the load.
61. **Compare like with like: a gradient on one source against a curve on
    another source is not a Taylor check.** The consistency check failed
    because it compared a fineweb gradient with a *mix-weighted* curve — two
    different functions. On a like-for-like basis the two agreed to **4%**. A
    "FAILED" consistency check is sometimes an **objective mismatch**, not a
    real inconsistency, and the two demand opposite responses.
62. **A measurement in the wrong regime is not a weak measurement — it is a
    different measurement.** "The loss along the optimiser's update direction"
    was first taken at `alpha = 1` on a *unit-normalised* vector: a step of
    norm ~10, about **10,000×** the real one. At the real scale the same
    quantity changed sign and changed meaning. *State the regime of every
    measurement in the same units the system actually operates in.*
63. **A mechanism hypothesis needs a control cell, because a measurement with
    no control cannot tell "this direction is special" from "every direction
    is like this."** The "flat direction" hypothesis was falsified by the
    control it never had: the drift direction raises the loss **several times
    more** than random directions of the same length. The control was worth more than
    the hypothesis — it is what turned a plausible story into a wrong one, and
    therefore into a *correctable* one. **A hypothesis without a control is a
    belief; a hypothesis with one is a test.**
64. **"The corrected probe" is not a state a project reaches once.** The probe
    that had just fixed three defects had **two more of its own**, both found
    only when it was run **in full** rather than in its short mode — a mode
    that is convenient for iteration and that can *hide a defect*. Every probe
    needs **its own gate**, and the gate must be exercised against the probe
    **as it will actually be run**.
65. **A gate that has never been seen to fail is a gate nobody has tested.**
    The sign check was verified by **reintroducing the bug**: at which point
    the self-test reported four failures and exited non-zero. *A check that
    cannot fail is not a check; a check that has never failed is unchecked.*
66. **Name the objective of every number, including the ones inside your own
    reconciliation table.** Three arms of the table whose job was to reconcile
    two measurements were read on **two different functions**. They coincided
    in the probe's short mode because the only source *was* that source; the
    full run has three, and they diverge. The table about mixing objectives
    was mixing them — inside the write-up of the mistake. *If two numbers are
    to be subtracted, they must be the same function, and that has to be
    checked, not assumed.*
67. **Do not type a number that an artefact can produce.** Every table in the
    second project's geometry write-up is **rendered** from its JSON by a
    script, with a `--check` mode that reports whether the document still
    matches. A quick run's ratio and a first run's R² values were once
    quoted side by side — both true, from different runs.
68. **A field you write is not a field you filled.** The second project's
    artefact carried a `"checkpoints": {}` entry that was **initialised and
    never populated**, so it read as *"no checkpoints were used"* while the
    write-up quoted three. Nothing read it, so nothing complained. *An empty
    field in an artefact is a trap for the next reader, and the next reader
    is the person who has to decide whether to trust it.*
69. **An artefact must name the code that produced it, and a record must have
    one front door.** The artefact now records the sha256 of the probe that
    wrote it, so that "this artefact was produced by the final version of the
    probe" is a checkable statement rather than an assumption — the same
    rule this project already applies to logs (*a log must name the version
    it certifies*). And the whole divergence record is checked by **one**
    read-only command that prints **one table with one verdict**, with its
    own proof that it can report a failure. *A record that cannot be checked
    with one command is not a record; it is a folder.*
70. **A defect shared by two probes cannot be found by either probe's own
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
71. **A control that fires is worth more than a run that passes.** The gate
    that caught the defect above had been registered **before** the arms ran,
    and it was allowed to say no. It cost about an hour of CPU and it was
    free. Had the two probes agreed, the same defect would have shipped into
    a published number. *Register the gate before the experiment, and let it
    say no.*
72. **Copy a saved state before you load it into something that will mutate
    it.** `copy.deepcopy` the checkpoint's optimiser state before every
    `load_state_dict`. A saved state is not a constant: loading it twice and
    stepping twice gives two different optimisers, and the second starts from
    the first one's momentum.
73. **A gradient must be computed at the state it claims to describe.** In the
    same probe, one arm's gradient was computed after another arm had stepped
    the model — so it was the gradient at the *stepped* weights. Reload the
    base state before every gradient.
74. **Preserve the artefact of a failed run.** The failed run's JSON and log
    are kept, with their STATUS and the diagnosis. *A failed run that is
    deleted teaches nothing and can be repeated by the next person.*
75. **A paradox is not settled by an argument — settle it by reconstructing
    the thing that actually happened.** The second project's trajectory's
    loss *rose* while a single step *lowered* it, and no amount of reasoning
    about the contradiction could reconcile them. What reconciled them was
    replaying the trainer's **exact** next batch (the data policy was seeded
    and deterministic), recomputing the real step with the checkpoint's own
    optimiser state, and measuring before and after — **0 GPU-hours**. *When
    two facts cannot be added, find the thing that would make them
    addable.*
76. **Register the interpretation before the arms run, and compute it.** The
    second project's probe had four possible outcomes, written down **before**
    any arm produced a number, and the classification was implemented as
    **code** that reads the artefact. The verdict therefore cannot be edited
    into a conclusion after the fact — and a renderer that quotes the numbers
    of a **failed** run must refuse to print them, which is why the
    fail-safe guard is itself covered by a selftest.
77. **A decomposition of the wrong thing looks exactly like a finding.** The
    second project's first per-parameter breakdown measured where the
    parameters **move** (the drift chord — the MLP at 96.5%), and it was
    read as "the MLP carries the divergence". But the chord is not what
    moves the model; the **momentum** is. When the momentum was decomposed
    instead, the **retention** group led at every checkpoint (43.1% / 48.4%
    / 60.6%). *Before decomposing, ask what the decomposition is a
    decomposition **of** — and whether the thing being decomposed is the
    thing that moves the model.*
78. **Two decompositions that disagree are not necessarily a contradiction —
    they may be two different questions.** The chord decomposition and the
    momentum decomposition used different displacements (a 250-step chord
    vs one step), different base points, different objectives, and
    different semantics (a counterfactual whose rows do **not** sum to
    100%, versus a partition of disjoint coordinate sets). Printed side by
    side without that statement, they manufacture a fake conflict; printed
    side by side **with** it, they are complementary. *When two
    decompositions disagree, enumerate every way they could be measuring
    different things before concluding that one of them is wrong.*
79. **Disclose an ambiguity in your own preregistration instead of quietly
    picking the convenient reading.** The carrier rule said "some group
    reaches 60%" without saying **at which checkpoints** — and one group
    reached it at one of three. The arms had already run when that was
    noticed, so the **stricter** reading was applied and the amendment was
    published, with a note that the ambiguity did not change the practical
    conclusion. *A preregistration is a promise about how you will read
    your own data; breaking it quietly is worse than a gap in it that you
    admit.*
80. **A tool that prints a credential error is not evidence about the
    credential.** The Kaggle CLI refused every command by calling a **live**
    token "expired" — the introspection response omitted the `active` field
    the client required, and the client's type **defaults a missing field to
    `False`**. The sibling endpoint answered HTTP 200 with the same token and
    the same headers; the kernels endpoint answered 401 for every auth shape.
    *Calibrate a diagnostic against a known-good signal on the same host
    before believing it, and never tell someone to rotate a credential until
    a control call has shown the credential is what is broken.*

---

## 8. How to reproduce

```powershell
cd X:\Ai\df_lite
$env:PYTHONIOENCODING="utf-8"

# the three closed experiments' reports
python scripts\p6_report.py --runs kaggle\out_p6\dflite\runs\p6 --out P6_RESULT.md
python scripts\test_detect_divergence.py      # 26/26
python scripts\p6_report_selftest.py          # 8/8
python scripts\p6_push_check_selftest.py      # 8/8

# the P6 diagnosis
python runs\_diag_p6_arm_order.py
python runs\_diag_p6_copypos_rate.py
python runs\_diag_p6_g0_reference.py
python runs\_extract_p6_circuit.py
python runs\_verify_p6_claims.py
```

```powershell
cd X:\ai\Temp\deltakeep
python runs\verify_all.py            # the ONE-COMMAND check of the whole divergence record
python runs\verify_all.py --self-test  # prove it can report a failure
python runs\validate_pretrain_kernel_fixes.py   # 34/34
python scripts\publish_gate.py --self-test       # negative control
python scripts\publish_gate.py --remote          # credential-free remote check
```

Everything is at **$0** and on the public repositories:

- <https://github.com/karthikeyanV2K/df_lite> — the science
- <https://github.com/karthikeyanV2K/deltakeep> — the second project
- Browser-only download (no account, no git):
  `https://github.com/karthikeyanV2K/df_lite/archive/refs/heads/master.zip`
  and the same for `deltakeep`.

---

## 9. What comes next, in the order we decided

*Updated 2026-11-30. P7 is **closed** and superseded; the deltakeep LR
hypothesis is **falsified**; the "800-step probe is running" line below was
already out of date when it was written.*

| # | next step | cost | why |
|---|---|---|---|
| 1 | **Copy `df_lite_handover.zip` to two places** (cloud drive + an email attachment) | 5 minutes | **The single irreplaceable action.** It carries the whole project, the corrected record, and `CHECKSUMS.txt`. The hash changes on every rebuild, so read it from the `.sha256` sidecar next to the archive. |
| 2 | **Rotate the author's own Kaggle token** | 5 minutes, in a browser | The only outstanding human step in the security story, and the only one the API cannot do for us. `https://www.kaggle.com/settings/account` → generate a new token → copy the old `access_token` to `access_token.old` → paste the new one into `access_token` → `python runs\_revoke_leaked_token.py --alias main --include-main --token-file "$env:USERPROFILE\.kaggle\access_token.old"` → `python runs\_fresh_check_token.py "$env:USERPROFILE\.kaggle\access_token"` → delete the `.old` copy. Full text in `FAMILY_HANDOVER.md` §3c. |
| 3 | **Finish and publish the paper** | days, $0 | The paper is a draft; §7.1e and C6 now carry the second project's confirmation. This is the highest-value GPU-free item left. |
| 4 | **deltakeep: one more mechanism probe** (the retention write/decay gate imbalance) | 0 GPU-h, ~1 CPU-h | **PARTLY DONE (2026-11-30).** The next-step probe **exonerated the data policy** (Case A): the trainer's own exact next step is downhill at every checkpoint, replayed from the published shards. The rise is the **accumulation**, and the momentum-wiped arm makes the step **more downhill** at 3/3 checkpoints — so the momentum-vs-gradient gap is the **coupling**. The **carrier** is then measured too: decomposing the checkpoint's *own* stored momentum into disjoint per-group pieces, **`retention` leads at every checkpoint** (43.1% / 48.4% / 60.6% of the uphill effect), classified `DIFFUSE`. What remains open is *why* that momentum points uphill — the leading candidate is the retention write/decay gate imbalance (mean_b 0.503→0.549, mean_a 0.463→0.295). **Do not launch a GPU run** until it is isolated. |
| 5 | A 350M scaling point | ~55–65 GPU-h, 2–3 weeks | The third point on the 44M → 126M → 350M curve at the same 1.47B-token budget. The corpus (2B tokens) is the ceiling, not the quota. |
| 6 | Optionally delete the two pre-redaction repositories | 2 minutes | `gh auth refresh -h github.com -s delete_repo`, then `gh repo delete karthikeyanV2K/df_lite_pre_redaction --yes` and the same for `deltakeep_pre_redaction`. Both are already private and unreachable anonymously; this only tidies up. |


---

## 10. For the family

If you read one thing, read **`FAMILY_LETTER.md`** in the `df_lite`
repository. It is one page, in plain language, and it says what is worth
keeping and what to do with it.

Everything is public and needs no account:

- the two repositories, downloadable as zip files from a browser;
- `df_lite_handover.zip` — the whole `df_lite` project in one file, with a
  `CHECKSUMS.txt` inside and a `.sha256` sidecar next to it (the archive
  cannot contain its own hash, so the hash lives beside it);
- `FAMILY_LETTER.md`, `FAMILY_HANDOVER.md` and `KNOWLEDGE_TRANSFER.md`.

The Kaggle datasets (`p6-lm44m-pretrain-data`, `p4-craft-ckpts`,
`p3-common`, `p2-common-readset`, `p2-seed31415-ckpts`, and deltakeep's six
`corpus-v3-*`) are all **public** and were verified with **no token at all**.

**What is not finished:** one browser step (rotate the author's Kaggle
token), and one open scientific question (does the deltakeep retention
architecture train at all). Both are named above and in the repository
rather than left for you to discover.

---

*This document is the product. The model is worth approximately nothing; the
knowledge is worth something. It was written so that it survives the author.*
