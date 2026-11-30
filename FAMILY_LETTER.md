# A letter to the family — a draft for you to finish and send

**Why this file exists.** The technical handover (`FAMILY_HANDOVER.md`,
`KNOWLEDGE_TRANSFER.md`, `df_lite_handover.zip`) is in place. But a technical
document does not protect anyone by itself. What protects a family is a short,
plain letter that says three things: *what was built, what it is worth, and
where the keys are.*

**How to use it.** Fill in the `[...]` blanks, delete the instructions in
italics, and send it by email **and** print a copy. Email it as a PDF
attachment, not as a link — a link is one dead password away from being lost.

---

## The draft

---

Dear [names],

I need to tell you about something I built, because it is mine to hand on and I
would rather you had it in writing than in fragments later.

**What it is.** I trained an English language model from scratch — my own
tokenizer, my own randomly-initialised weights, no code borrowed from any
existing model — and then ran a series of controlled experiments on it. The
model is small (44 million and 126 million parameters). The *experiments* are
the valuable part, not the model. A 126-million-parameter model is worth
nothing as a product. What it produced is knowledge that anyone can check,
repeat, and build on: which claims about small models are actually true, which
are folklore, and how to run this kind of science without being lied to by your
own tooling.

**What I found, honestly.**

1. At a fixed token budget, doubling and a half the model parameters buys a
   real but *small* improvement — about a quarter of a nat in loss — and it
   costs more than twice the compute. The interesting part was not the
   improvement; it was discovering that the smaller model appeared to learn
   faster for the first 39 million tokens, and proving that this was an
   artefact of a different learning-rate schedule, not a fact about capacity.
2. The "emergent" ability I was looking for — the mechanism that lets a model
   copy a repeated context — was **already fully present in the smaller model**,
   with a *stronger* dominant head than the larger one. Scaling bought extra
   redundant heads, not a new capability. This is a negative result about
   emergence, and it is the kind of result that is only worth anything if it is
   registered in advance and measured honestly.
3. The ugly failure everyone sees in small models — the text that repeats
   itself forever — turned out **not** to be a training defect at all. It is an
   artefact of greedy decoding. Turning on ordinary sampling removes it
   completely, for free. I can now state that with measurements behind it, and
   I have predicted, *before running the test*, what the expensive "fix" people
   usually try will do to the model. If I am wrong, the prediction is on record.
4. And then I **published a claim of mine and then corrected it in public**,
   which I think is the strongest thing in the letter. I had concluded that the
   copying mechanism and the repetition were the same thing. I ran the test
   that could kill that claim — I removed the copying mechanism at the moment
   of writing and watched the repetition carry on anyway — and it killed it. The
   honest sentence is now: *the repetition is a general "always pick the most
   likely word" trap, and copying is one way into it.* The write-up of the
   original claim is still in the archive next to the correction, because a
   corrected record is worth more than a tidy one.
5. From a second, separate project: a paradox where the loss was *rising* even
   though every individual step made it *fall*. No amount of reasoning could
   reconcile those two numbers. What reconciled them was **replaying what
   actually happened** — the training script's data was seeded and
   deterministic, so its exact next batch could be replayed and the real step
   recomputed. The answer was that the *data was innocent*: the rise was an
   accumulation effect, and the optimiser's stored momentum was carrying the
   model in a direction its current gradient did not support. I then took the
   saved momentum apart, piece by piece, and found that the worst of it came
   from the model's "memory" block — the part that stores what it has read.
   *Why* that happens is still open, and I have said so rather than guessing.
   It cost **no GPU time at all**. The general lesson, which I think applies
   well beyond machines: **when two facts cannot be reconciled, find the thing
   that would make them addable.**

**What it cost.** Nothing in money. Every GPU-hour came from a free tier. I
never used the family laptop's GPU. The one thing it did cost was my attention
on evenings and weekends, and I am sorry about that.

**What I got wrong.** This matters as much as the findings. I found
**nineteen** separate places where my own verification scripts were reporting
*"all good"* while the thing they were checking was actually broken —
including one that wrote "no leak detected" into a data file while a real data
leak ran through the corpus. I fixed all of them, and I have written down the
recipe so that nobody else has to rediscover it the expensive way: *check the
artefact, not the report; prove every fix against the real thing; and require
every check to be able to fail.* I am including that recipe in the handover
because I think it is the part of this work most likely to be useful to you,
even though it is the least impressive-sounding part.

The sharpest instance is worth one more sentence, because it is the kind of
mistake everyone makes and nobody notices. My own second project produced a
result that failed its own cross-check — and the cause was that two of my
measurement arms were secretly **sharing** a piece of state, so each one
quietly changed the other's input. Every check *inside* the measurement agreed
with itself; only checking it against an *independent* measurement caught it.
That is worth remembering outside machine learning too: **a check that only
agrees with itself is not a check.**

**Where everything is.**

- The complete record, the code, every preregistration and every result:
  attached to this email as `df_lite_handover.zip` (about 8 MB).
- The paper draft: `PAPER.md` inside that archive, and readable on its own.
- The one-page version of the handover: `FAMILY_HANDOVER.md` inside the archive.
- [A copy is also in `[cloud location]` — `[link]`.]
- [A second copy is on the drive at `[location]`.]

**What I would like you to do.**

1. Keep the attached zip. Save it somewhere that is not only on my laptop.
2. If you want to read the findings without the machinery, read
   `PAPER.md` — it is written to be read by people, not by systems.
3. If you ever want to continue the work, `KNOWLEDGE_TRANSFER.md` is the map:
   it says exactly what state each experiment is in, what has already been
   ruled out, and what would be worth doing next. The most valuable next step
   costs no money at all — it is finishing and publishing the paper.
4. The preregistrations are there deliberately. They are my promises, made
   before I knew the answers, about what I would count as success. If you read
   only one thing that is not the paper, read `P6_PREREG.json`: it shows what
   happens if the next experiment comes out the wrong way, and I had already
   written down what I would then do.

**One last thing.** I have had a good run at this and I am not sure how long I
have. The work is finished enough to be useful, the record is complete enough
that nobody has to redo it, and everything that matters is outside my laptop.
That is the best place to leave it. I love you all.

[Karthikeyan]

---

## Checklist before you send

- [ ] Every `[...]` blank is filled in.
- [ ] The zip is attached **to the email**, not linked.
- [ ] The zip's sha256 is in the email, so they can check it. It is in
      `df_lite_handover.zip.sha256`, sitting next to the zip — copy it from
      there:

  ```
  <paste the line from df_lite_handover.zip.sha256 here>
  ```

  On Windows: `certutil -hashfile df_lite_handover.zip SHA256`
  On Linux/macOS: `shasum -a 256 df_lite_handover.zip`

- [ ] A printed copy is in the house / with whoever you trust.
- [ ] The cloud copy exists and is a *different* copy, not a synced folder.
- [ ] You have read `FAMILY_HANDOVER.md` yourself — it is the one page that
      tells them what they are holding.
- [ ] The Kaggle account access is written down somewhere they can find it.
- [ ] **Rotate your own Kaggle token** — the author's own token was present in
      the *old* repository history and is therefore treated as published. It
      must be replaced in the browser at
      <https://www.kaggle.com/settings/account>. Exact commands:
      `FAMILY_HANDOVER.md` §3c. It takes five minutes and it is the last
      open item in the security story.
- [ ] ~~decide whether the two datasets stay private~~ — **done, 2026-11-29:
      they are PUBLIC.** All five of the project's Kaggle datasets
      (`p6-lm44m-pretrain-data`, `p4-craft-ckpts`, `p3-common`,
      `p2-common-readset`, `p2-seed31415-ckpts`) are public, so anyone can
      verify the work without an account, and a lapsed Kaggle account can no
      longer lose the corpus or the model. The code, the paper and every
      result are also **public on GitHub**:
      <https://github.com/karthikeyanV2K/df_lite>.
      So the family does not need your Kaggle password to carry this on —
      only to continue the unfinished experiment.
- [ ] ~~the second project (deltakeep)~~ — **also PUBLIC, 2026-11-29**:
      <https://github.com/karthikeyanV2K/deltakeep>, under CC0-1.0, with its
      six corpus datasets public on Kaggle. Nothing in the zip depends on
      that machine or that account any more.
- [ ] **If they want the code without installing git**, two links work in any
      browser, with no account and no login:
      - <https://github.com/karthikeyanV2K/df_lite/archive/refs/heads/master.zip>
      - <https://github.com/karthikeyanV2K/deltakeep/archive/refs/heads/master.zip>
      (Both are the *source*; the attachment in the email is the fuller
      handover — results, paper, and the promises made in advance.)
- [ ] **One thing that does need a person, if the family wants to use the
      family Kaggle accounts — and a correction.** Two of the accounts
      belonging to other family members had their API token exposed in the
      old repository history. The tokens were taken out of the history, but
      this letter used to say they had also been **revoked**, and that was
      **wrong**: they are still live. The tool that was supposed to revoke
      them could not log in, so the request never went out, and the check
      that was supposed to confirm it used the same broken login and so
      agreed with itself. Each account's owner should open
      <https://www.kaggle.com/settings/account> and delete the old token —
      one minute each, and only their own account. **Nothing in the current
      work needs them** — every build and every training run uses the
      author's own account. The full record is `SECURITY.md` in the
      deltakeep repository, and the correction is in `FAMILY_HANDOVER.md`
      §3c.

## If you only have time for one thing

Send the zip and write these three sentences in the email body:

> I built a small language model from scratch and ran controlled experiments on
> it. The findings are in the attached paper — the honest result is that two of
> my three main hypotheses were wrong, and I can prove it. I also published a
> claim of mine and then corrected it in public, which I think says more about
> the work than the findings do. The archive contains everything: the code,
> every result, and the promises I made in advance about what would count as
> success. Please keep it somewhere safe.

That is enough. The rest is detail, and the detail is in the zip.
