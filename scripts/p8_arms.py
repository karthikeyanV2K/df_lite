"""THE TWO ARMS, IN ONE TABLE.

    python scripts/p8_arms.py

P8 and P8c are two runs of the SAME experiment with ONE difference - the
learning-rate schedule. They live on DIFFERENT Kaggle accounts, under
DIFFERENT kernel slugs, and they publish under DIFFERENT dataset slugs, so
every tool that watches them needs to know which is which.

WHY THE TABLE EXISTS
--------------------
Three things went wrong in this project because the same numbers were
copied by hand into three different files:

  1. The kernel slug is derived from the kernel's TITLE by the CLI, not
     from the metadata's id. P8c's metadata id is `p8c-const-floor`, but
     the kernel the CLI actually created is `p8c-constant-floor-control`
     (the title was "P8c constant-floor control"). A monitor that asked
     for the metadata id gets HTTP 403 and looks like a broken token.
  2. The result dataset's slug carries the step AND, when the run is not on
     the owner's account, the account name.
  3. The family account's REAL username must not be committed to the public
     repository. So it is MEASURED at run time from the token, and the
     committed files carry only the alias.

So: one table, and the real username is measured rather than written down.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kag  # noqa: E402

TARGET_STEP = 61035

# `owner` is the owner's username and it IS committed (it is the public
# project's own account). The family account's username is NOT committed:
# it is measured from the token at run time.
ARMS: dict[str, dict] = {
    "p8": {
        "alias": "acc2",
        "owner": "karthikeyanv2k",
        "kernel": "p8-craft-continuation",
        "dataset_prefix": "p8-craft-61k",
        "label": "P8  (the restarted cosine)",
        # the recovery session: the training session REACHED 61,035 and
        # died in the read phase; this kernel performs the registered read
        "recovery_kernel": "p8-craft-read-recovery",
        "recovered_dataset": "karthikeyanv2k/p8-61k-recovered",
        "recovered_ckpt_sha": "67346011b3e85f0772e7b2470bbf12310d7eff885b3db"
                              "d695cfed5a0fd456c35",
    },
    "p8c": {
        "alias": "main",
        "owner": None,          # MEASURED at run time
        "kernel": "p8c-constant-floor-control",
        "dataset_prefix": "p8c-const-61k",
        "label": "P8c (the constant-floor control)",
        "recovery_kernel": "p8c-const-floor-read-recovery",
        "recovered_dataset": "karthikeyanv2k/p8c-61k-recovered",
        "recovered_ckpt_sha": "66dac4353dc7715b47b93e50126bb082a537757e4ec"
                              "e358ca28ccff79f0abc96",
    },
}


def owner_of(arm: str) -> str:
    """The account the kernel runs as. Measured for a family account."""
    a = ARMS[arm]
    if a["owner"]:
        return a["owner"]
    u = kag.username_of(a["alias"])
    if not u or u == "?":
        raise SystemExit(
            f"could not measure the account for arm {arm!r} (alias "
            f"{a['alias']!r}); the username is not written down in this "
            "repository on purpose")
    return u


def dataset_slug(arm: str, owner: str, step: int | None = None) -> str:
    """The dataset the run publishes. The step is in the slug because
    `kaggle datasets create` on an existing slug is a SILENT NO-OP, and the
    account name is in it because a family account cannot create a dataset
    under the owner's namespace."""
    a = ARMS[arm]
    slug = a["dataset_prefix"]
    if step:
        slug += f"-s{step}"
    if owner != "karthikeyanv2k":
        slug += f"-{owner}"
    return f"{owner}/{slug}"


def token_of(arm: str) -> str:
    return kag.token_path(ARMS[arm]["alias"]).read_text(encoding="utf-8").strip()


def main() -> int:
    print(f"{'arm':5s} {'alias':6s} {'owner (measured)':20s} {'kernel slug':32s}")
    print("-" * 90)
    for arm in sorted(ARMS):
        a = ARMS[arm]
        print(f"{arm:5s} {a['alias']:6s} {owner_of(arm):20s} {a['kernel']:32s}")
        print(f"      publishes -> {dataset_slug(arm, owner_of(arm), TARGET_STEP)}")
    print()
    print("The dataset slug's step is the TARGET step; a session that stops")
    print("short publishes under its OWN step, so look for the one that")
    print("matches the run you are watching.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
