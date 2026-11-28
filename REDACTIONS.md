# REDACTIONS.md — what was removed from the public repository, and why

**Date:** 2026-11-29
**Applies to:** every commit in this repository's history, and every file in the
working tree.

---

## 1. The short version

**Three** Kaggle account names that belong to **other people** were replaced with
stable pseudonyms:

```
family-acc1     family-acc3     family-acc4
```

Nothing else was changed. Not a threshold, not a seed, not a metric, not a
verdict, not a preregistered prediction, not a single number in any result
document.

The owner's own account (`karthikeyanv2k`) is **kept** — it owns this repository
and is the subject of the entire record.

> **This document deliberately does not contain the original identifiers.** A
> redaction record that names what it redacted is not a redaction. The
> identifier → pseudonym map is held privately by the owner, and the exact
> per-file diff is recorded in the private copy of this document that accompanies
> it.

---

## 2. Why

This project used GPU quota on Kaggle accounts that belong to family members.
**Their consent to that use has not been obtained.** The project's own working
rule, recorded in `KAGGLE_ACCOUNTS.md`, is:

> "using family members' accounts for one project is a decision for their
> owners, not something to do silently."

Publishing the repository unredacted would have published, without asking:

- the **usernames** of three uninvolved people, in a searchable, permanently
  archived place;
- the **fact that their GPU quota was used** for this research;
- the **exact slugs of their private Kaggle kernels** (e.g.
  `family-acc1/p3-arms-acc1`), which are not readable by anyone else but which
  become guessable once published.

None of that is needed to reproduce, verify, or understand any result in this
repository.

---

## 3. What was NOT redacted, and why that matters

| Kept | Why |
|---|---|
| The owner's own account name | It owns the repo and is the subject of the record |
| The token **file names** (`access_token.acc1` …) | A filename is not an identity |
| The account **count** (four) and **distinctness** | The scientific claim: the first quota audit was wrong, and was caught by a negative control |
| Every **quota number** | The methodology depends on knowing there was budget |
| Every **kernel slug, relative to its pseudonym** | The experiment record |
| Every **preregistered criterion, threshold, seed, arm, metric and verdict** | The science |
| Every **number in every result document** | The science |

The redaction is a **privacy edit, not a scientific edit**. It is auditable: the
diff against the pre-redaction commit touches **14 files** and makes **49
replacements**, every one of them a single-token substitution of an account name
for its pseudonym. On the preregistration files the diff is literally three lines
changed, each one token.

---

## 4. The information is not lost

The map is **trivially re-derivable on the owner's own machine**, with no
private file at all:

```powershell
python scripts/kaggle_token_identity.py
```

That script reads each `~/.kaggle/access_token*` file and asks Kaggle which
account it belongs to, printing the table that was redacted here. The
pseudonym-to-alias association is also visible in the redacted documents: the
token file `access_token.acc1` is always paired with `family-acc1`.

So the redaction hides the identities **from the public** without hiding any
**fact** from the owner.

---

## 5. How it was done

| Piece | Where |
|---|---|
| The redaction tool (public, contains **no** identifiers) | `scripts/redact_private_identities.py` |
| The identifier → pseudonym map (**private**, git-ignored) | `_private/redaction_map.json` |
| Working-tree application | `python scripts/redact_private_identities.py --apply` |
| Working-tree audit | `python scripts/redact_private_identities.py --check` |
| **History** audit | `python scripts/redact_private_identities.py --check-history` |

The tool deliberately does **not** contain the identifiers it removes: a public
script that shipped its own de-anonymisation key would have made the redaction
worthless. The map lives in `_private/`, which is in `.gitignore` and has never
been committed.

The history was rewritten with `git filter-repo --replace-text`, and the
pre-redaction state is preserved locally as the git ref `pre-redaction-backup`
and the branch `backup-pre-redaction` — **not** pushed.

**The archive builder carries its own leak gate.** `scripts/build_handover_archive.py`
reads the private map and refuses to pack any member containing a third-party
identifier. That gate is not hypothetical: it fired on the first draft of this
very document, which had quoted the mapping table — a redaction record that names
what it redacted is not a redaction.

---

## 6. How to undo it

If the owners of those three accounts consent, one command restores the original
names everywhere, including in the history:

```powershell
# 1. put the real names in the map
#    _private/redaction_map.json  ->  {"map": {"real-name": "family-acc1", ...}}
# 2. re-apply to the working tree
python scripts/redact_private_identities.py --apply
# 3. rewrite the history
git filter-repo --force --replace-text _private/replace-text.txt
#    where replace-text.txt holds one "real==>pseudonym" line per identifier
# 4. force-push
git push --force origin master
```

**Until that is done, this repository is the form that should be public.**
