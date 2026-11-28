# Licence notes

`LICENSE` in this repository is the **Creative Commons CC0 1.0 Universal**
Public Domain Dedication, and contains nothing but the CC0 legal code — so
that GitHub's licence detector recognises it and the repository page shows
the correct badge.

CC0 was chosen because it is the **same licence already declared on the
project's Kaggle datasets** (`CC0-1.0`), and because it places no restriction
on reuse — including commercial teaching use — which is the entire point of
releasing this work.

## The upstream corpora are a separate matter

The public-domain datasets this project **trains on** are published upstream
under their own terms, several of them **CC BY-SA 4.0**:

| Corpus | Upstream source | Upstream licence |
|---|---|---|
| fineweb | HuggingFaceFW / fineweb | CC BY-SA 4.0 |
| wikipedia | Wikipedia dumps | CC BY-SA 4.0 |
| stories | TinyStories | MIT |
| python | stacksmol / python-code | CC BY-SA 4.0 |
| drills | generated arithmetic | CC0-1.0 |
| instructions | OpenHermes / CodeAlpaca / no_robots | their own terms |

**Nothing in this repository inherits those terms.** The corpora themselves are
not redistributed here; they remain at their upstream URLs, and anyone
re-running the pipeline fetches them from there under their own licences.

What this project **releases** under CC0-1.0 is:

- the **tokenized derivatives** it publishes as Kaggle datasets (declared
  CC0-1.0 on Kaggle);
- all **code**, **documentation**, **results**, **preregistrations** and
  **analysis outputs** in this repository.

If you redistribute a corpus that *this project* published as a Kaggle
dataset, you inherit CC0-1.0 for that tokenized derivative. If you fetch the
*original* corpus, you inherit its upstream terms. Both are stated on the
dataset pages themselves.
