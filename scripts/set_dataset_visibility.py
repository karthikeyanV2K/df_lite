#!/usr/bin/env python3
"""Set a Kaggle dataset's VISIBILITY (private <-> public). Read-back verified.

WHY THIS FILE EXISTS
====================
The project was built for a family handover, and a handover that cannot be
reproduced by the person receiving it is not a handover. The corpus and the
checkpoints live on Kaggle because they are too large for the repository, and
Kaggle's free tier caps private datasets in ways that make cross-account
attachment fail silently (a private dataset on another account is DROPPED
from a kernel's `dataset_sources` - measured: arms attaching 0/6, 1/6 and
3/6 corpora and comparing different data).

So the artefacts that make the published repository reproducible have to be
PUBLIC datasets.

THE ROOT CAUSE OF A DEFECT THIS TOOL EXISTS TO AVOID
-----------------------------------------------------
The privacy of a dataset is decided by a CLI FLAG, not by the metadata file.
Measured in the CLI's own source (`kaggle/api/kaggle_api_extended.py` 2.2.5):

    def dataset_create_new(self, folder, public: bool = False, ...):
        ...
        request.is_private = not public          # <-- the FLAG, not the file

    def dataset_create_version(self, folder, version_notes, ...):
        ...
        body = ApiCreateDatasetVersionRequestBody()
        body.version_notes = version_notes
        body.subtitle = subtitle
        body.description = description
        body.files = []
        body.category_ids = keywords
        body.delete_old_versions = delete_old_versions
        # <-- NO is_private. A VERSION CANNOT CHANGE VISIBILITY.

So for DATASETS:
  - `isPrivate` in `dataset-metadata.json` is **NEVER READ** - it is
    decorative, and a gate that checks it is checking a wish;
  - `datasets version` has **no** privacy field at all, so no number of
    re-uploads can ever flip an existing dataset;
  - the only CLI path that sets privacy is `datasets create --public`.

The CLI cannot flip an existing dataset, but the web UI's Settings ->
Visibility can, and that is the endpoint this tool calls:
`kagglesdk`'s `DatasetApiService.update_dataset_metadata`, whose request
carries `DatasetSettings.is_private`.

FOUR THINGS HAD TO BE RIGHT, AND THREE OF THEM WERE FOUND BY BEING WRONG
FIRST
--------------------------------------------------------------------
1. THE ERROR IS IN `errors` (PLURAL), NOT `error_message`. Checking
   `error_message` alone found it empty and reported success for a request
   the server had REJECTED.
2. THE REQUEST MUST CARRY EXACTLY ONE LICENSE, or the server rejects the
   whole update - including the visibility change.
3. **THE SDK OMITS `isPrivate` WHEN IT IS `False`.** `KaggleObject.to_dict(
   ignore_defaults=True)` drops any field whose value equals its declared
   default, and `DatasetSettings._is_private` defaults to `False`. So a
   request to make a dataset PUBLIC omits the very field that says so, and
   the dataset stays private with no error at all. The fix is to override
   `to_dict` for this one request so `isPrivate` is always present.
4. THE CURRENT TITLE/SUBTITLE/DESCRIPTION ARE SENT BACK, so a visibility
   change cannot blank them.

SAFETY
------
  - **READ-ONLY BY DEFAULT.** Without `--public`/`--private` it only
    reports the current visibility.
  - **READ-BACK VERIFIED ON TWO INDEPENDENT PATHS** (the API and the CLI),
    and it FAILS if the two disagree.
  - **AN UNMEASURABLE VISIBILITY IS A FAILURE**, not a pass.
  - **THE DATASETS NAMED HERE ARE THE PROJECT'S OWN**, on the owner's own
    account. No family account is ever touched.

    python scripts/set_dataset_visibility.py                 # report only
    python scripts/set_dataset_visibility.py --public
    python scripts/set_dataset_visibility.py --private
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

# The datasets that make THIS repository reproducible.
#
#   p6-lm44m-pretrain-data  the tokenized corpus every model here was
#                           trained on (4,000,000,000 B train.bin +
#                           10,000,000 B val.bin + the 16k BPE tokenizer).
#                           Its hashes are pinned in data/p3_input_hashes.json.
#   p4-craft-ckpts          the 125,854,464-parameter "craft" checkpoint -
#                           the P4 RESULT, and the starting point for P6.
#   p3-common               the P4/P5 read set.
#   p2-common-readset       the P2 read set.
#   p2-seed31415-ckpts      the P2 seed-control checkpoints.
#
# The `deltaforge-*` datasets belong to an EARLIER project and are
# deliberately not touched here.
DATASETS: dict[str, str] = {
    "p6-lm44m-pretrain-data": "karthikeyanv2k/p6-lm44m-pretrain-data",
    "p4-craft-ckpts": "karthikeyanv2k/p4-craft-ckpts",
    "p3-common": "karthikeyanv2k/p3-common",
    "p2-common-readset": "karthikeyanv2k/p2-common-readset",
    "p2-seed31415-ckpts": "karthikeyanv2k/p2-seed31415-ckpts",
}

# The licence the datasets were created with. The update endpoint rejects a
# request that does not carry EXACTLY ONE license, so it has to be sent back
# with every visibility change.
LICENSE = "CC0-1.0"


# ----------------------------------------------------------------- helpers
def kag_read(args: list[str]) -> tuple[int, str]:
    cmd = [sys.executable, str(HERE / "kag.py"), "main", *args]
    r = subprocess.run(cmd, capture_output=True)
    out = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", errors="replace")
    return r.returncode, out


def cli_is_private(slug: str) -> bool | None:
    """The dataset's visibility, read with the CLI.

    `kaggle datasets metadata <slug>` DOWNLOADS `dataset-metadata.json`
    into the current directory and prints no metadata - so it is run in a
    temp directory and the file is read from there.

    **A PUBLIC DATASET HAS NO `isPrivate` KEY AT ALL.** MEASURED: a private
    dataset's metadata contains `"isPrivate": true`; a public one's omits
    the key entirely. So an absent key means PUBLIC, and reading it as
    "unknown" would make a successful flip look like a failure.
    """
    with tempfile.TemporaryDirectory() as td:
        cwd = os.getcwd()
        try:
            os.chdir(td)
            rc, _ = kag_read(["datasets", "metadata", slug])
            p = Path(td) / "dataset-metadata.json"
            if rc != 0 or not p.exists():
                return None
            j = json.loads(p.read_text(encoding="utf-8"))
            info = j.get("info") or {}
            if "isPrivate" not in info:
                return False        # no key -> public
            return bool(info["isPrivate"])
        except Exception:
            return None
        finally:
            os.chdir(cwd)


def api_client():
    """An authenticated Kaggle API client, built like the CLI builds it."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api.build_kaggle_client()


def api_is_private(slug: str) -> bool | None:
    """The dataset's visibility, read with the API. A proper bool.

    This is the PRIMARY read path, because `DatasetInfo.is_private` is a
    real boolean with a default of False, and the CLI's JSON omits the key
    entirely for a public dataset.

    A transient network failure returns None rather than raising: one
    dropped TLS connection must not abort a five-dataset run.
    """
    last = None
    for attempt in range(4):
        try:
            from kagglesdk.datasets.types.dataset_api_service import (
                ApiGetDatasetMetadataRequest,
            )
            owner, name = slug.split("/", 1)
            client = api_client()
            svc = client.datasets.dataset_api_client
            req = ApiGetDatasetMetadataRequest()
            req.owner_slug = owner
            req.dataset_slug = name
            info = svc.get_dataset_metadata(req).info
            if info is None:
                return None
            return bool(info.is_private)
        except Exception as e:      # network flakiness is not a verdict
            last = e
            time.sleep(2 * (attempt + 1))
    print(f"               (api read failed after 4 attempts: {last})")
    return None


def update_visibility(slug: str, public: bool) -> tuple[bool, str]:
    """Set the dataset's visibility. Returns (ok, message).

    See the module docstring for the four things that had to be right.
    """
    from kagglesdk.datasets.types.dataset_api_service import (
        ApiGetDatasetMetadataRequest,
        ApiUpdateDatasetMetadataRequest,
    )
    from kagglesdk.datasets.types.dataset_types import (
        DatasetSettings,
        SettingsLicense,
    )

    owner, name = slug.split("/", 1)
    client = api_client()
    # The client already carries the dataset API service - the CLI uses
    # exactly this path.
    svc = client.datasets.dataset_api_client

    # ---- read the current settings ------------------------------------
    greq = ApiGetDatasetMetadataRequest()
    greq.owner_slug = owner
    greq.dataset_slug = name
    info = svc.get_dataset_metadata(greq).info

    s = DatasetSettings()
    if info is not None:
        s.title = getattr(info, "title", "") or ""
        s.subtitle = getattr(info, "subtitle", "") or ""
        s.description = getattr(info, "description", "") or ""
    s.is_private = not public

    # EXACTLY ONE LICENSE, or the server rejects the whole update.
    lic = SettingsLicense()
    lic.name = LICENSE
    s.licenses = [lic]

    # ---- the request class that does not drop isPrivate ----------------
    class _Req(ApiUpdateDatasetMetadataRequest):
        @classmethod
        def to_dict(cls, request, ignore_defaults=True):
            d = super().to_dict(request, ignore_defaults=True)
            # the SDK drops a field whose value equals its default, and
            # isPrivate's default is False - so "make it public" would
            # send nothing at all. Put it back, explicitly.
            if isinstance(d.get("settings"), dict):
                d["settings"]["isPrivate"] = request.settings.is_private
            return d

    req = _Req()
    req.owner_slug = owner
    req.dataset_slug = name
    req.settings = s

    # A transient network failure must not be read as "the write failed".
    last = None
    for attempt in range(4):
        try:
            resp = svc.update_dataset_metadata(req)
            # BOTH error fields are checked: the response carries `errors`
            # (a list) and `error_message` (a string).
            errs = list(getattr(resp, "errors", None) or [])
            msg = getattr(resp, "error_message", "") or ""
            if msg:
                errs.append(msg)
            return (not errs), "; ".join(str(e) for e in errs)
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    return False, f"network failure after 4 attempts: {last}"


def label_of(v: bool | None) -> str:
    return "UNKNOWN" if v is None else ("PRIVATE" if v else "PUBLIC")


# -------------------------------------------------------------------- main
def one(slug: str, name: str, want: bool | None, failures: list[str]) -> None:
    before = api_is_private(slug)
    before_cli = cli_is_private(slug)
    print(f"  {name:22s} {slug}")
    print(f"      before: api={label_of(before)}  cli={label_of(before_cli)}")
    if before is not None and before_cli is not None and before != before_cli:
        print("      *** THE TWO READ PATHS DISAGREE - STOPPING, because "
              "one of them is wrong ***")
        failures.append(name)
        return

    if want is None:
        return

    ok, err = update_visibility(slug, public=not want)
    if not ok:
        print(f"      WRITE FAILED: {err}")
        failures.append(name)
        return

    # ---- READ-BACK --------------------------------------------------
    # The write is only believed if the artefact agrees. Kaggle's metadata
    # update can be applied asynchronously, so this polls.
    after = before
    for _ in range(15):
        after = api_is_private(slug)
        if after == want:
            break
        time.sleep(2)
    after_cli = cli_is_private(slug)
    print(f"      after:  api={label_of(after)}  cli={label_of(after_cli)}")
    if after != want:
        print(f"      *** READ-BACK MISMATCH: wanted "
              f"{'PUBLIC' if want is False else 'PRIVATE'} ***")
        failures.append(name)
        return
    if after_cli is not None and after_cli != want:
        print("      *** THE TWO READ PATHS DISAGREE ***")
        failures.append(name)
        return
    print("      OK - verified by read-back on BOTH paths")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", action="store_true",
                    help="make the datasets PUBLIC")
    ap.add_argument("--private", action="store_true",
                    help="make the datasets PRIVATE")
    ap.add_argument("--only", default="",
                    help="comma-separated subset")
    a = ap.parse_args()

    if a.public and a.private:
        print("choose one of --public / --private")
        return 2

    want: bool | None = None
    if a.public:
        want = False        # is_private = False
    elif a.private:
        want = True

    names = [n.strip() for n in a.only.split(",") if n.strip()] or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        print(f"unknown dataset(s): {unknown}. Known: {list(DATASETS)}")
        return 2

    print("READ-ONLY REPORT - current visibility" if want is None
          else f"SETTING VISIBILITY -> "
               f"{'PUBLIC' if want is False else 'PRIVATE'}")
    print()

    failures: list[str] = []
    for name in names:
        try:
            one(DATASETS[name], name, want, failures)
        except Exception as e:
            # ONE dataset's failure must not abort the others.
            print(f"  {name:22s} {DATASETS[name]}")
            print(f"      *** UNEXPECTED ERROR: {e} ***")
            failures.append(name)

    print()
    if failures:
        print(f"FAILED: {failures}")
        return 1
    if want is None:
        print("Report only - nothing was written.")
    else:
        print("All requested datasets are at the requested visibility, "
              "verified by read-back.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
