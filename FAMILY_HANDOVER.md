# FAMILY HANDOVER - plain language

**For family members. No technical knowledge needed to read this.**
Written 2026-11-21 by the person who started the project.

---

> ## ⚠ DO THIS FIRST - it takes five minutes and it is the only irreplaceable part
>
> Everything in this project lives on one computer's disk. Disks fail.
> This one file is the whole project - the code, every result, the scientific
> record, and the instructions for finishing the last experiment:
>
> ```
> X:\Ai\df_lite\df_lite_handover.zip
> ```
>
> **Copy it to TWO places:** a cloud drive (Google Drive / OneDrive /
> Dropbox) **and** an email attachment to yourself. Send the email as an
> **attachment**, not a link.
>
> The file next to it, `df_lite_handover.zip.sha256`, is the archive's
> fingerprint. Put that hash in the email too, so they can check they
> received the right file:
>
> ```
> certutil -hashfile df_lite_handover.zip SHA256      # Windows
> shasum -a 256 df_lite_handover.zip                  # Linux / macOS
> ```
>
> Section 5 has the full details. **Do that part before anything else in
> this document** - the rest is worth reading, but only this part cannot be
> redone.

---

## 1. What this is, in one paragraph

A computer program was taught to write English from scratch - no internet text
was copied, no existing AI was downloaded. It was built as a **research
instrument**, not as a product: the point was to *measure* things honestly
rather than to make something impressive. It was run on free Kaggle computers
(Google's free GPU service) and cost **no money**. The result is a small
working model plus a careful scientific record of what was proven, what was
disproven, and what is still unknown.

The practical finding that matters: **the model repeated itself when writing
long text**, and we now know exactly what stops it, and we know the exact
setting to use. That is a complete, usable answer.

We also found *how* it copies: specific "attention heads" in the network that
copy text the model has just seen. Turning them off really does stop the
copying, and costs almost nothing in quality.

**But we then checked whether the copying was the *cause* of the repetition,
and it was not.** Switching those heads off at the moment of writing removed
the copying — and the repetition carried on anyway. So the honest explanation
is: *the repetition is a general "always pick the most likely word" trap, and
copying is one way into it.* We published that correction rather than quietly
editing it away, and the method that produced it is the part worth inheriting.

**Since then, the training-side alternative was also tested** — and it turned
out to be the *wrong* answer: the training fix does stop the repetition, but
only by damaging the very mechanism that lets the model copy patterns at all,
and it costs a measurable amount of quality. The simple setting (use
sampling instead of always picking the most likely next word) is better on
every count and costs nothing. That result is recorded in `P6_RESULT.md` and
`P6_ANALYSIS.md`.

---

## 1a. The one document to read first

**[`LESSONS.md`](LESSONS.md)** — the handbook. Everything the two projects
learned about running real science on $0 of compute, written to be taught,
with the real numbers and the check that now catches each failure.

If you only have time for one thing: `FAMILY_LETTER.md`. If you have an
hour: `LESSONS.md`.

---

## 2. What is finished and safe

Nothing needs to be done for these to be true. They are written down, with
their evidence, in plain files:

- The model was trained from scratch and **works**: it is measurably better
  than a smaller model given the same amount of text.
- We **found and proved the mechanism behind the copying**: specific
  "attention heads" in the network that copy previously-seen text. Removing
  them removes the copying behaviour and costs almost nothing in quality.
  (This is about *copying* — the last bullet below is about *repetition*, and
  the two are not the same thing. We got that wrong once and corrected it.)
- We **found the setting that fixes the repetition** for everyday use
  (sampling instead of always picking the most likely next word). It was
  measured on both models over 20 test prompts.
- The **honest negative results** are recorded too - including the one that
  said "this feature was already present in the smaller model, so the bigger
  model did not add it".
- **And we corrected one of our own published conclusions.** We had said that
  the repetition and the copying were the same thing. A direct test showed
  that was wrong: removing the copying heads at the moment of writing really
  does stop the copying, and the repetition **carried on regardless** (it
  even got slightly worse). The correct statement is that *the repetition is
  a general "always pick the most likely word" trap, and copying is one way
  into it*. The correction is in `PAPER.md` §5.5 and `LESSONS.md` §0, and
  the method that caught it is the part worth inheriting: **the check was
  written down before the result, and it said what to do if the result
  contradicted us.**

---

## 3. What is still running, and what (if anything) you need to do

**The main experiments are finished, and nothing is running unattended.** Every
result below was produced on the laptop's CPU or on Kaggle's free GPU tier, and
no job is in flight. The only thing that genuinely needs a human is optional
and is in §3c.

### 3a. The deltakeep project's training arms — FAILED, and we corrected the record

The *other* project (`deltakeep`, a different model architecture) had three
training runs that all **diverged** — each reported "finished" while its loss
was climbing to 25–51 nats. A 36-minute probe appeared to find the cause and
the fix: the learning rate was thought to be 10× too high, and at the measured
value (3e-5) the same model on the same data looked like it trained cleanly to
5.88 nats.

**That was wrong, and we found out and said so.** The full 5,444-step re-run at
3e-5 **diverged anyway** — the guard caught it at step 1,530 and deliberately
published no checkpoint, so nothing broken was saved. The probe had been about
**1.9× too short** to reach the failure it was meant to exclude, and it had
stopped while still **0.29 nats above its own best value**, never recovering
from it. The write-up had even said, in its own words, *"800 steps is not
5,444 — the re-runs are therefore the real test"* — and then, one section
later, answered the question the probe could not answer anyway.

- **Nothing is running now.** No further training has been launched, and none
  should be until the cause is known.
- The cause is **still open**, and it is being worked on with **zero-GPU**
  experiments (analysing the checkpoints that were already downloaded), because
  a free GPU-hour is better spent after the answer is known than before.
- **Ten** things have been **ruled out** by measurement, not by argument: the
  training data (independently verified), the optimiser's step size, a single
  catastrophic step, the retention state's explosion, the "flat direction"
  hypothesis, the "one group carries it" hypothesis, the "the gradient is
  just noise" hypothesis, the "it replayed a batch it had already trained on"
  hypothesis, and — as of 2026-11-30 — **the data policy itself**, which was
  exonerated by *replaying the trainer's exact next batch* and recomputing the
  real step (0 GPU-hours): the trainer's own next step is **downhill at every
  checkpoint**, exactly like a fixed comparison batch, so the rise is the
  **accumulation**, not the data. The best evidence is a control arm:
  **wiping the stored momentum made the step more downhill at 3 of 3
  checkpoints**, which identifies the **gap between the optimiser's momentum
  and its current gradient** as the *coupling* that turns a locally-good step
  into a globally-rising trajectory.
- **And the "carrier" has been measured too.** The second decomposition asked
  a different question from the first — not *where did the parameters move?*
  but *which parameters' saved momentum is pointing the wrong way?* — and it
  decomposed the checkpoint's **own** saved optimiser state into separate
  pieces, one per kind of parameter, and measured the loss after each piece
  on its own. The answer: the **retention** part leads **at every checkpoint**
  (43.1%, 48.4%, 60.6% of the wrong-way effect), and its share is **growing**.
  The registered 60% mark is reached at only one of the three checkpoints, so
  the honest label is "**spread out, with a clear leader**" rather than "one
  culprit". What is still open is *why* that saved momentum points the wrong
  way — the leading candidate is the retention block's write/dead-gate
  imbalance — and the two earlier decompositions disagree, which is itself
  informative: they were measuring **different things** (where the weights
  moved, versus which saved momentum is harmful). **No further training run
  is warranted until the mechanism is isolated.**
- **If it fails**, the record says so honestly: see
  `X:\Ai\Temp\deltakeep\docs\PRETRAIN_DIVERGENCE.md` — or, if that path is
  gone, the **public** copy at
  <https://github.com/karthikeyanV2K/deltakeep/blob/master/docs/PRETRAIN_DIVERGENCE.md>.
  Either way it carries the original claim, the measurement that falsified
  it, and the correction, side by side.

**Why this is in a family handover at all:** because *how* the wrong answer
was found and corrected is the most useful thing in this whole project. A
cheap, fast measurement looked like it settled an expensive question. It did
not — and the way that was caught is a recipe a family member can use in
ordinary life, not just in machine learning. It is written up in
`PAPER.md` §7.1e–§7.1f and `LESSONS.md` §1.14–1.16 and §7 rules 59–76.

**And the second wrong answer, which is the better lesson.** When the
geometry probe was finally run, its first version had **three measurement
defects** — including one where a tied parameter silently voided an entire
group of the experiment, so the group reported "no effect" and that was read
as a finding. All three were found by **checks**, not by reading the code, and
none of them produced an error message. The one that matters beyond
machine learning: **a measurement with no control cell cannot tell "this
thing is special" from "everything behaves like this"**, and the hypothesis
that had been quietly assumed was killed the moment its control was finally
run.

**And then the "fixed" probe turned out to have two more defects of its own**
— found only when it was run in full rather than in its short mode. One was a
**sign error** that made two numbers which agreed to better than 1% look like
they disagreed by 200%. The other was the reconciliation table quietly
comparing **two different measurements** — the exact mistake the table existed
to prevent. And then the record's own verifier found a **sixth**, of a
different kind: the saved artefact carried a field that had been created but
never filled, so it read "no checkpoints were used" while the write-up quoted
three. The general lesson, which is worth more than any of the specifics:

> **"The corrected version" is not a state a project reaches once. Every
> measurement needs its own check, run against the measurement **as it will
> actually be run**. And a check that has never been seen to fail is a check
> nobody has tested.**

If you take one thing from this entire project, take that one. It applies to a
spreadsheet, a medical result, and a bank statement as much as to a neural
network.

**And one more, from the day the paradox was finally solved (2026-11-30).**
The second project's loss was *rising* while a single optimiser step *lowered*
it, and no amount of reasoning could reconcile the two numbers. What reconciled
them was **replay**: the trainer's data policy was seeded and deterministic, so
its **exact** next batch could be replayed rather than approximated, the real
step recomputed, and the loss measured before and after. The answer was that
**the data was innocent** — the trainer's own next step was downhill at every
checkpoint — and that the rise came from the **accumulation**, with the
optimiser's stored momentum carrying the trajectory in a direction the current
gradient did not endorse.

And it nearly went wrong. The probe's **first** run **failed its own
cross-check** at all three checkpoints, because PyTorch's optimiser keeps the
saved momentum tensors **by reference** and updates them **in place** — so
every arm that loaded the same checkpoint's state was secretly sharing one
momentum. Every check *inside* the probe agreed with itself; only the check
against an **independent** measurement could see that both were wrong in the
same way.

> **An internal consistency check is not a correctness check.** And a control
> that fires is worth more than a run that passes: the gate had been written
> down before the experiment and was allowed to say no, so the defect was
> caught for the price of an hour of CPU instead of being shipped into a
> published number.

The failed run's own record is **kept**, not deleted — with its status and the
diagnosis — because a failed run that is deleted teaches nothing and can be
repeated by the next person.

**And one command checks the whole thing.** The second project's record — the
corrected write-up, the probe, the artefact — is verified by a single
read-only script that runs the probe's own gates, checks that the write-up
still matches the artefact, checks **every quoted number** against the
artefact with its own independent formatting, and prints **one table with one
verdict**:

```
python runs\verify_all.py
```

It is in the second project's repository. It has its own proof that it can
report a failure. **A record that cannot be checked with one command is not a
record; it is a folder** — and this one can.

### 3b. The P7 experiment — FINISHED, and it changed one of our conclusions

P7 was the direct test of the project's most quoted claim: does removing the
copying mechanism *at the moment of writing* break the repetition loop? It
trains nothing, costs **0 GPU-hours and no money**, and ran on the laptop's
CPU.

**The answer was no, and we said so in public.** Removing the copying heads
at the moment of writing demonstrably worked (the mechanism was gone) — and
the repetition loop *did not break*. It got slightly worse. So one of our
published sentences was **withdrawn and corrected**, in `PAPER.md`,
`README.md` and `LESSONS.md`. The correction is the most valuable single
result in the project, because it shows the method catching its own error.

- **Nothing to do.** The full machine-readable result is `P7_RESULT.md`; the
  plain-English version is `LESSONS.md` §0 and `PAPER.md` §5.5.

### 3c. The one thing that genuinely needs a human (optional)

**Rotating the owner's own Kaggle API token** is a 5-minute job, one step of
which is in a browser. It is recommended, because that token was once
committed to git and is therefore, by this project's own rule, *published*.
It is still live.

**The order matters.** Install the new token **first**, then revoke the old
one from a saved copy — otherwise the old token can no longer be found and
the leaked credential stays live forever. The commands below do it in that
order, and the revoke tool refuses to touch anything that is not a
*recorded* leaked credential, so it cannot revoke the wrong thing.

```
:: 1. browser: https://www.kaggle.com/settings/account  -> create a NEW token
:: 2. keep a copy of the OLD one, and install the NEW one
copy "$env:USERPROFILE\.kaggle\access_token" "$env:USERPROFILE\.kaggle\access_token.old"
notepad "$env:USERPROFILE\.kaggle\access_token"      :: paste the NEW token, one line, no quotes
:: 3. revoke the OLD one (it is still a recorded leaked credential)
cd /d X:\Ai\Temp\deltakeep
python runs\_revoke_leaked_token.py --alias main --include-main --token-file "$env:USERPROFILE\.kaggle\access_token.old"
:: 4. confirm the NEW token works, then delete the saved copy
python runs\_fresh_check_token.py "$env:USERPROFILE\.kaggle\access_token"
del "$env:USERPROFILE\.kaggle\access_token.old"
```

**Nothing breaks if this is never done** — it is hygiene, not a blocker.

**⚠ CORRECTION (2026-11-30): the family tokens are NOT revoked. We were wrong,
and the correction is in this file because the family needs the truth.**

This file previously said the two family tokens (`family-acc3`,
`family-acc4`) "are already revoked and need nothing". **They are still
live.** What actually happened is worth reading, because it is the same
failure the whole project is about:

- the tool meant to revoke them **could not authenticate**, because of the
  CLI bug described below, so **the revoke request was never sent**;
- the check meant to confirm the revocation **used the same broken
  authentication**, so it reported "revoked" — and it reported "revoked" for
  the owner's own token, which is **known to be live**. A check that agrees
  only with itself is not a check.

Measured now, against the server rather than against the CLI:

| token file | account it really belongs to | still authorises requests? |
|---|---|---|
| `access_token` | the owner's own account | **YES** |
| `access_token.acc1` | a family member's account | **YES** |
| `access_token.acc3` | a family member's account | **YES** |
| `access_token.acc4` | a family member's account | **YES** |

(Read them with `python runs\_diag_kaggle_token_liveness.py` — it prints the
account each token really belongs to. The placeholders used elsewhere in this
project — "family-acc1", "family-acc3", "family-acc4" — are **not** the real
account names; the real ones are what the diagnostic prints, and the owner
should keep them written down somewhere safe. They are deliberately not
written here, because this file goes into an archive that gets copied around.)

**The API cannot fix this.** `POST /api/v1/tokens/revoke` answers **HTTP 401
"Unauthorized access"** from this computer, with the owner's own credential
and with the family member's credential alike. The only way is the web page:

> **Each account's owner should open <https://www.kaggle.com/settings/account>
> and delete the old token.** That takes a minute each. Until then, those
> three tokens are published and working.

This is not a reason to panic — the tokens only grant Kaggle API access, they
cannot touch anything else on the computer — but it **is** a reason to do the
three minutes.

**What rotating will NOT fix (measured, so you do not spend the 5 minutes
expecting it to).** The Kaggle command line on this computer currently
refuses every command with *"Authentication required"*, and it logs *"Ignoring
invalid/expired access token"*. The token is **not** expired: the server
answers HTTP 200 with the right account name, and the same token lists
datasets successfully. The CLI requires a response field (`active`) that the
server does not send, and its own code treats a **missing** field as
`False` — so it calls a working token "expired". Separately, the
**kernel endpoints answer 401/403 to everybody** on this account; that part
is not about the token at all, and no amount of rotating will change it.

**So, after rotating, the dataset commands should work and the kernel
commands will probably still not.** That is expected, and it is not a reason
to rotate twice. If you want the kernel side to work, Kaggle has to grant the
`kernels.get` permission to this token — that is Kaggle's side, not ours, and
there is nothing in the command line we can do about it.

**Also worth knowing:** because kernel status cannot be read from this
computer, we **cannot check from here whether a Kaggle job is running**. The
honest answer to "is anything running?" is *"this tool cannot see it"*. You
can check on the Kaggle website under **Code → Your Work**. As of the last
measurement, nothing was running: every experiment on this project was run on
the laptop's **CPU**, using **0 GPU-hours**.

---

## 4. The accounts (please read - this is the part that can go wrong)

There are **four Kaggle accounts** whose tokens are stored on this computer.
**Three of them belong to other family members.** They were used for earlier
work by their owners.

| Token file | Account | Whose it is |
|---|---|---|
| `access_token`, `access_token.acc2` | `karthikeyanv2k` | the author (main project account) |
| `access_token.acc1` | `family-acc1` | a family member - **theirs** |
| `access_token.acc3` | `family-acc3` | a family member - **theirs** |
| `access_token.acc4` | `family-acc4` | a family member - **theirs** |

Two things to respect:

1. **Do not use the other three accounts** for this project without their
   owners agreeing. Kaggle treats using other people's accounts as a policy
   problem, and the quota and the data belong to them. The project used only
   the main account and never needed more.
2. **Do not delete or move the token files.** They are in
   `C:\Users\karth\.kaggle\`.

If the main account is ever closed, two private datasets on it disappear:
the **text corpus** and the **trained model checkpoint**. Copies of both are
also on this computer (`kaggle/out_data\pretrain_data\train.bin` and
`kaggle\out_p4_s3_v4\dflite\runs\lm126m_craft\ckpt.pt`).

> **DONE — 2026-11-29.** All five of the project's Kaggle datasets are now
> **PUBLIC**, so the account can be closed tomorrow and the project still
> works:
>
> | Dataset | What | Size |
> |---|---|---|
> | `karthikeyanv2k/p6-lm44m-pretrain-data` | the tokenized corpus (`train.bin`, `val.bin`, `tokenizer.json`) | 3.14 GB |
> | `karthikeyanv2k/p4-craft-ckpts` | the 126M craft checkpoint and the 44M base checkpoint | 1.38 GB |
> | `karthikeyanv2k/p3-common` | the P4/P5 read set | 0.5 MB |
> | `karthikeyanv2k/p2-common-readset` | the P2 read set | 1.0 MB |
> | `karthikeyanv2k/p2-seed31415-ckpts` | the P2 seed-control checkpoints | 232 MB |
>
> Verified with **no token at all**: the file list is readable, `val.bin`
> downloads, and its sha256 is byte-identical to the hash pinned in
> `MANIFEST.md`. The tool that did it is `scripts/set_dataset_visibility.py`,
> and it reads the visibility back on **two independent paths** after every
> write.
>
> The six `corpus-v3-*` datasets of the companion `deltakeep` project are
> public too.
>
> The code, the paper and the whole record are **public on GitHub**:
> **<https://github.com/karthikeyanV2K/df_lite>** — so even a closed Kaggle
> account and a dead laptop leave a complete, readable project behind.
>
> **DONE — 2026-11-29 (evening).** The companion project is public as well:
>
> | What | Where |
> |---|---|
> | `deltakeep` code, results, preregistrations, analysis | <https://github.com/karthikeyanV2K/deltakeep> |
> | the same, under a licence | CC0-1.0 (GitHub detects it) |
> | the six `corpus-v3-*` tokenized datasets | public on Kaggle |
>
> It was published with a **publication gate that has a negative control**
> (`scripts/publish_gate.py --self-test`): the gate must be made to *fail*
> before its PASS is believed. It was verified from the **outside** — an
> anonymous clone with the git credential helper emptied, scanning every
> blob the server serves (74 commits, 831 objects, no credential, no
> third-party identity, `parked/` in no commit, and the pre-redaction commit
> not fetchable by SHA).
>
> **One security note for the family — and a correction.** Three Kaggle API
> tokens were once committed to that repository, in an archived sub-project.
> They have been **removed from the history**, but they were **NOT revoked**,
> and this file previously said they were. The revocation tool could not
> authenticate (the Kaggle CLI bug, see §3c), and the verification used the
> same broken authentication — so it reported success for a request that was
> never sent. **All three tokens are still live** and each account's owner
> should delete it at <https://www.kaggle.com/settings/account>. Two of them
> belong to accounts owned by other family members, so those two accounts
> still have a working token on this computer. Nothing in the current
> pipeline needs them (every corpus build and every training arm runs on the
> owner's own account), so they can simply be left alone until their owners
> have a minute. The full record is `SECURITY.md` in the `deltakeep`
> repository.

---

## 5. What to back up, and where

Nothing here is on a server that will look after itself. The computer's disk
can fail.

**Priority 1 - small, and the only irreplaceable part (a few MB):**

Everything in `X:\Ai\df_lite` **except** the large `.pt`, `.bin` and
`.jsonl` files. That includes the code, every result document, every
preregistration, the runbook and the two handover documents. The ready-made
archive is:

```
X:\Ai\df_lite\df_lite_handover.zip
```

Copy it to **two** places: a cloud drive (Google Drive / OneDrive / Dropbox)
and an email attachment to yourself. That single file is the entire project:
the code, the results, the scientific record, and the instructions for
finishing the last experiment.

> **One command tells you whether the archive is still good.**
>
> ```
> python scripts\verify_all.py
> ```
>
> It runs every check in the project - the self-tests, the cross-checks
> between the paper's numbers and the raw results, the "is the result file
> still the one the code produces" check, and the archive's own checksums -
> and prints **one table with one verdict**. It changes nothing.
>
> It is read-only and takes seconds. If it ever says **FAIL**, the archive
> should not be trusted until the failing line is understood. (It also has
> its own proof that it can report a failure:
> `python scripts\verify_all.py --self-test`.)

> **Send the email as an ATTACHMENT, not as a link.** A link is one dead
> password away from being lost. The archive's sha256 is in the file
> `df_lite_handover.zip.sha256`, sitting **next to** the archive — put that
> hash in the email so they can check they received the right file:
>
> ```
> certutil -hashfile df_lite_handover.zip SHA256      # Windows
> shasum -a 256 df_lite_handover.zip                  # Linux / macOS
> ```
>
> The hash is in a *separate* file on purpose: a file cannot contain its own
> hash, and writing it inside the archive would change the archive and
> therefore the hash. Inside the archive there is a `CHECKSUMS.txt` that lists
> the sha256 of every other file inside it, so they can check the contents
> too.
>
> **`FAMILY_LETTER.md` is a ready-made letter to the family.** Fill in the
> `[...]` blanks, delete the instructions in italics, and send it with the zip
> attached. If you only have time for one thing, that letter plus the zip is
> the whole handover.

**Priority 2 - large, and reproducible:**

- the trained model `kaggle\out_p4_s3_v4\dflite\runs\lm126m_craft\ckpt.pt`
  (1.44 GB)
- the text corpus `kaggle\out_data\pretrain_data\train.bin` (3.8 GB)

These are also on the **public** Kaggle datasets (see §4), so Priority 2 is
already covered by two independent servers. One extra copy on a cloud drive or
an external disk is still worth having — it costs nothing and it means the
project survives the account, the laptop and the disk all at once.

**Priority 3 - everything else (about 20 GB of duplicates).** The same
checkpoint and the same tokenized corpus are stored several times over in
`kaggle\out_*`. They can be deleted to free space; they are copies, not
originals. **Do not delete `kaggle\out_data` or `kaggle\out_p4_s3_v4`** -
those two hold the only disk copies of the corpus and the trained model.

### The three copies of the project

| Where | What it is | If it dies |
|---|---|---|
| **GitHub** (public) | the whole code + paper + record, browsable | the code is still in the zip |
| **Kaggle** (public datasets) | the corpus + checkpoints + read sets | the corpus is still on the disk |
| **The zip** (cloud + email) | one file with everything (about 8 MB) | still on the disk, and still on GitHub |

No single failure takes the project down, and **none of the three depends on
the author's account being alive** — the GitHub repository and the Kaggle
datasets are public and do not.

**The second project's record is public too.** The `deltakeep` divergence
write-up — the corrected one, with every measurement, every falsified
hypothesis and every measurement defect in place — is at

```
https://github.com/karthikeyanV2K/deltakeep/blob/master/docs/PRETRAIN_DIVERGENCE.md
```

It is a **public repository**, so it survives the laptop, the disk and the
author's account. If the local path `X:\Ai\Temp\deltakeep\...` ever stops
existing, that URL still works.

---

## 6. If a curious relative asks "what did you actually build?"

Here is a version they can follow without any background:

> A small language model - about the size of a few dictionary definitions of
> parameters - was taught English from raw text, using only free computers
> rented from Kaggle. It can write fluent-sounding paragraphs, and it has a
> documented habit of repeating itself when it writes too long.
>
> We first thought we knew *why*: the model has learned a "copying"
> mechanism - two specific attention heads that recognise text it has already
> written and reproduce it. **A direct test showed that was wrong**, and we
> published the correction: the repetition is a general "always pick the most
> likely next word" trap, and copying is **one way into it, not the mechanism
> of it**. Turn the copying heads off and the copying stops - and the
> repetition carries on anyway, sometimes getting worse.
>
> The practical fix is free and was measured on both models over 20 test
> prompts: **let the model occasionally choose a less likely next word**
> (temperature 1.0 with top-k 50). That removes the repetition completely, at
> zero training cost. The expensive fix - retraining the model with a
> repetition penalty - is measurably **worse** on the repetition itself and
> costs real quality, so we are not recommending it.

### 6a. What it actually writes, right now

This is real output from the real trained checkpoint (16 layers, 12 heads,
768 dimensions, 1.47 billion tokens of training, the "craft" model), copied
straight out of `runs/demo_generation.json`. **The weights are identical in
all three rows. Only the decoder changed.**

**GREEDY (what a program does by default) - it loops:**

> The history of the Roman Empire begins
>
> 1. The Roman Empire was founded in 55 B.C.E., and was ruled by Emperor Constantine II.
> 2. The Roman Empire was founded in 55 B.C.E., and was ruled by Emperor Constantine II.
> 3. The Roman Empire was founded in 55 B.C.E., and was ruled by Emperor Constantine II.
> 4. The Roman Empire was founded in 55 B.C.E., and was ruled by Emperor Constantine II.

> In a small village by the sea,
>
> ... they took a boat and drove it across the sea. They stopped and took a boat and drove it across the sea. They stopped and took a boat and drove it across the sea. They stopped and took a boat and drove it across the sea. ...

**TEMPERATURE 1.0 + TOP-K 50 (the recommended setting) - it does not:**

> The scientist looked at the data and said,
>
> "In the future, it could be extended to other regions without significant
> impacts on climate turpentinos."
>
> Luckily enough, trapping heat in the atmosphere at various levels also
> helps in controlling the climate effects by lowering the temperatures at
> different points. With carbon storage, a warmer climate will have more
> spotting carbon in the atmosphere, providing greater insulation at higher
> latitudes.

Measured on the project's own metric (`copy8` = the share of repeated
8-word phrases), over 3 prompts:

| decoder | copy8 |
|---|---|
| GREEDY (the default) | **0.813** |
| TEMPERATURE 1.0 | 0.000 |
| TEMPERATURE 1.0 + TOP-K 50 | **0.000** |

**Be honest about what this is.** The text is grammatical and occasionally
interesting, and it is **factually wrong** (a 126M-parameter model knows the
*shape* of a Roman-history sentence, not the history). It is a research
instrument, not a product. The valuable part is the method that produced it
and the correction it forced us to publish.

---

## 7. A note to whoever reads this

The project was built the way people are told to build things and almost never
do: every prediction was written down **before** the expensive experiment, the
control groups were set up in advance, and the results that were
disappointing were published with the same prominence as the ones that
worked. That is why the conclusions in §2 are worth believing.

**And when the project found that one of its own conclusions was wrong, it
said so in public rather than quietly editing it away** — and the rule for
what to do in that case was written down *before* the experiment could
possibly produce that answer. That is the part worth inheriting.

Everything needed to carry it on is in the files. Nothing in this project
requires the author to be present.

---

## 8. Contacts and pointers

| Thing | Where |
|---|---|
| Plain-language handover (this file) | `X:\Ai\df_lite\FAMILY_HANDOVER.md` |
| Full technical handover | `X:\Ai\df_lite\KNOWLEDGE_TRANSFER.md` |
| How to run the last experiment | `X:\Ai\df_lite\P6_RUNBOOK.md` |
| The registered experiment and all amendments | `X:\Ai\df_lite\P6_PREREG.json` |
| Results, in order | `X:\Ai\df_lite\P*_RESULT.md` (P4, P5, P6) |
| The decoding fix, with numbers | `X:\Ai\df_lite\data\curves\DECODE_SWEEP.md` |
| Account forensics | `X:\Ai\df_lite\KAGGLE_ACCOUNTS.md` |
| The whole project | `X:\Ai\df_lite\` |
| Ready-to-copy archive | `X:\Ai\df_lite\df_lite_handover.zip` |
| **Check the whole record in one command** | `python scripts\verify_all.py` |
| The last experiment, and the correction it produced | `P7_RESULT.md`, `PAPER.md` §5.5 |
