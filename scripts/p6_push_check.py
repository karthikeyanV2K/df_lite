"""Verify that the P6 notebook that will run on Kaggle IS the registered one.

The kernel is generated from the repo (`scripts/build_p6_kernel.py`), so
nothing can drift silently - but only if somebody checks. This script does
that check and is meant to be run immediately before `kaggle kernels push`:

  1. every source file embedded in the notebook is byte-identical to the
     file in the repo;
  2. the live hashes in P6_PREREG.json (amendment A3) match the repo files;
  3. the arms, the lambda ladder, k, the schedule and the seeds in the
     notebook match the registration;
  4. the notebook's read commands use the registered flags (greedy, 200 new
     tokens, the registered P5 parameters, the control arm);
  5. the kernel metadata declares the two dataset sources and GPU;
  5b. WITH --remote: those datasets EXIST on Kaggle and hold the files the
     notebook will glob for;
  6. the embedded set is IMPORT-CLOSED, computed from the notebook by an
     AST scan - so a module that cannot be imported cannot ship.

Usage:
    python scripts/p6_push_check.py
    python scripts/p6_push_check.py --remote
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The paths can be overridden so the checker can be run against a CANDIDATE
# notebook (the negative control in scripts/p6_push_check_selftest.py uses
# this to prove the gate catches a notebook with a hole in its import set).
NB = Path(os.environ.get("P6_NOTEBOOK", ROOT / "kaggle" / "push_p6" / "p6_ul.ipynb"))
META = Path(os.environ.get("P6_META", ROOT / "kaggle" / "push_p6" / "kernel-metadata.json"))
PREREG = Path(os.environ.get("P6_PREREG", ROOT / "P6_PREREG.json"))

# repo path -> the destination the notebook writes it to
EXPECTED_FILES = {
    "model/gpt.py": "model/gpt.py",
    "train/pretrain.py": "train/pretrain.py",
    "train/ckpt_utils.py": "train/ckpt_utils.py",
    "train/cpt_bpe.py": "train/cpt_bpe.py",
    "train/pretrain_ul.py": "train/pretrain_ul.py",
    "eval/batchgen.py": "eval/batchgen.py",
    "eval/fast_sample.py": "eval/fast_sample.py",
    "eval/p5_induction.py": "eval/p5_induction.py",
    "scripts/p6_eval.py": "scripts/p6_eval.py",
    "scripts/copy_pressure.py": "scripts/copy_pressure.py",
    "scripts/repeat_prevalence.py": "scripts/repeat_prevalence.py",
}

# the datasets the kernel mounts, and the FILES it must find inside them.
# These names are the ones the notebook's VERIFY cell globs for, so the
# remote check and the notebook cannot drift apart silently.
EXPECTED_DATASETS = {
    "karthikeyanv2k/p6-lm44m-pretrain-data": [
        # EITHER layout is acceptable: the registered one (a folder) or the
        # flattened one that `datasets create --dir-mode zip` actually
        # produces. The notebook accepts both and asserts the tokenizer's
        # sha256 and train.bin's size, so a wrong mount cannot pass.
        "pretrain_data/tokenizer.json",
        "tokenizer.json",
    ],
    "karthikeyanv2k/p4-craft-ckpts": [
        "craft_ckpt.pt",
    ],
}

# --remote turns on the NETWORK check that asks Kaggle whether those
# datasets exist and hold those files. It is off by default so the
# offline gate (and its negative control) stays fast and deterministic,
# but the gate ALWAYS prints which datasets it expects, so an offline run
# can never be mistaken for a verified one.
REMOTE = "--remote" in sys.argv

# the files the prereg pins by hash, and the key it pins them under
PINNED = {
    "train/pretrain_ul.py": "train/pretrain_ul.py",
    "eval/p5_induction.py": "eval/p5_induction.py",
    "eval/fast_sample.py": "eval/fast_sample.py",
    "scripts/p6_eval.py": "scripts/p6_eval.py",
    "scripts/p6_report.py": "scripts/p6_report.py",
    "scripts/p6_report_selftest.py": "scripts/p6_report_selftest.py",
    "scripts/repeat_prevalence.py": "scripts/repeat_prevalence.py",
    "scripts/copy_pressure.py": "scripts/copy_pressure.py",
    "scripts/build_p6_kernel.py": "scripts/build_p6_kernel.py",
    "scripts/p6_push_check.py": "scripts/p6_push_check.py",
    "scripts/loop_pressure.py": "scripts/loop_pressure.py",
    "model/gpt.py": "model/gpt.py",
}

failures: list[str] = []
notes: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    for p in (NB, META, PREREG):
        if not p.exists():
            print(f"MISSING {p}")
            sys.exit(1)

    nb = json.loads(NB.read_text(encoding="utf-8"))
    meta = json.loads(META.read_text(encoding="utf-8"))
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))

    # ---- 1. the embedded sources match the repo ----
    embedded: dict[str, str] = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        m = re.match(r"%%writefile /kaggle/working/dflite/(\S+)\n", src)
        if not m:
            continue
        rel = m.group(1)
        body = src[m.end():]
        embedded[rel] = sha256_bytes(body.encode("utf-8"))

    for repo_path, dst in EXPECTED_FILES.items():
        if dst not in embedded:
            fail(f"the notebook does not embed {repo_path}")
            continue
        repo_hash = sha256_bytes((ROOT / repo_path).read_bytes())
        if repo_hash != embedded[dst]:
            fail(f"{repo_path}: notebook {embedded[dst][:16]} != repo {repo_hash[:16]}")
        else:
            notes.append(f"notebook == repo: {repo_path}")

    # ---- 2. the prereg's live hashes match the repo ----
    # The hash blocks live in the amendments; later amendments supersede
    # earlier ones, so they are merged in order (later wins).
    live: dict = {}
    for am in prereg.get("amendments") or []:
        for key, val in am.items():
            if key.startswith("artifact_hashes_at_amendment"):
                live.update(val)
    for repo_path, key in PINNED.items():
        if key not in live:
            fail(f"the prereg pins no hash for {key}")
            continue
        pinned = live[key].split()[0]
        actual = sha256_bytes((ROOT / repo_path).read_bytes())
        if pinned != actual:
            fail(f"{repo_path}: the prereg pins {pinned[:16]} != repo {actual[:16]}")
        else:
            notes.append(f"prereg == repo: {repo_path}")

    # ---- 3. the arms and the schedule match the registration ----
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    arms = prereg["design"]["arms"]
    expect_arms = {
        "A0": (arms["A0_control"]["ul_lambda"], arms["A0_control"]["ul_k"]),
        "A1": (arms["A1_primary"]["ul_lambda"], arms["A1_primary"]["ul_k"]),
        "A2": (arms["A2_dose_low"]["ul_lambda"], arms["A2_dose_low"]["ul_k"]),
        "A3": (arms["A3_surgical"]["ul_lambda"], arms["A3_surgical"]["ul_k"]),
    }
    m = re.search(r"ARMS = (\[.*?\])\n", all_src)
    if not m:
        fail("could not find the ARMS list in the notebook")
    else:
        nb_arms = {name: (lam, k) for name, lam, k in eval(m.group(1))}
        if nb_arms != expect_arms:
            fail(f"the notebook's arms {nb_arms} != the registered {expect_arms}")
        else:
            notes.append(f"arms match: {expect_arms}")

    sched = prereg["design"]["schedule"]
    for key, pattern in (
        ("ft_steps", r"FT_STEPS = (\d+)"),
        ("ft_warmup", r"FT_WARMUP = (\d+)"),
    ):
        mm = re.search(pattern, all_src)
        if not mm or int(mm.group(1)) != sched[key]:
            fail(f"the notebook's {key} does not match the registration "
                 f"({sched[key]})")
    mm = re.search(r"FT_LR = '([^']+)'", all_src)
    if not mm or float(mm.group(1)) != float(sched["ft_lr"]):
        fail(f"the notebook's ft_lr ({mm.group(1) if mm else '?'}) does not "
             f"match the registration ({sched['ft_lr']})")
    if f"SEED = {prereg['seed_ledger']['pretrain_and_finetune_seed']}" not in all_src:
        fail("the notebook's seed does not match the seed ledger")
    if "BATCH, ACCUM = 8, 2" not in all_src:
        fail("the notebook's batch/accum does not match the registered geometry")

    # ---- 4. the read commands use the registered flags ----
    for needle, why in (
        ("'--max_new', '200'", "the generation read must use 200 new tokens"),
        ("'--control', 'A0'", "the control must be A0, not the first ckpt"),
        ("'--n_seq', '128'", "the P5 read must use the registered n_seq"),
        ("'--L', '64'", "the P5 read must use the registered L"),
        ("'--seed', '50505'", "the P5 read must use the registered seed"),
        ("'--eval_seed', '12345'", "the P5 read must use the registered eval seed"),
        ("'--val_batches', '20'", "the P5 read must use the registered val batches"),
        ("'--topk', '3'", "the P5 read must use the registered topk"),
        ("'--windows', '6'", "the mechanism probe must use the registered windows"),
        ("'--seed', '20261120'", "the mechanism probe must use the registered seed"),
    ):
        if needle not in all_src:
            fail(f"the notebook: {why} (missing {needle})")

    # ---- 5. the kernel metadata ----
    if not meta.get("enable_gpu"):
        fail("the kernel does not request a GPU")
    if meta.get("machine_shape") != "NvidiaTeslaT4":
        fail(f"the kernel's machine_shape is {meta.get('machine_shape')}, "
             "not NvidiaTeslaT4")
    srcs = set(meta.get("dataset_sources") or [])
    for need in ("karthikeyanv2k/p6-lm44m-pretrain-data",
                 "karthikeyanv2k/p4-craft-ckpts"):
        if need not in srcs:
            fail(f"the kernel does not declare the dataset source {need}")
    if meta.get("enable_internet"):
        fail("the kernel has internet enabled; it does not need it")

    # ---- 5z. THE TITLE MUST RESOLVE TO THE DECLARED ID -----------------
    #
    # Kaggle DERIVES THE SLUG FROM THE TITLE. The `id` field is not the
    # slug - it is a declaration, and a wrong one is silently ignored.
    #
    # MEASURED on the first push of this very kernel:
    #   kaggle kernels push -p kaggle\push_p6
    #   -> "Your kernel title does not resolve to the specified id. This may
    #       result in surprising behavior."
    #   -> the kernel was created at karthikeyanv2k/p6-anti-repetition-penalty
    #      and NOT at the declared karthikeyanv2k/p6-ul. `kaggle kernels list`
    #      shows the former; `kaggle kernels status karthikeyanv2k/p6-ul`
    #      answers "Permission 'kernels.get' was denied ... wrong kernel slug".
    #
    # The cost of that mismatch was not the push - it was that every
    # downstream command that names the kernel (`kernels status`,
    # `kernels output`, `kernels logs`) would have addressed a kernel that
    # does not exist, which on a free tier means a session nobody can read.
    #
    # The slug rule Kaggle uses is the standard one: lower-case, spaces and
    # punctuation replaced by hyphens, runs collapsed. This check reproduces
    # it and fails when the declared id does not match.
    def kaggle_slug(title: str) -> str:
        s = re.sub(r"[^a-z0-9]+", "-", title.strip().lower())
        return s.strip("-")

    title = meta.get("title") or ""
    declared = (meta.get("id") or "").rsplit("/", 1)[-1]
    actual = kaggle_slug(title)
    if declared != actual:
        fail(f"the kernel's title {title!r} slugifies to {actual!r}, but "
             f"the declared id is {declared!r} - Kaggle will create the "
             f"kernel at {actual!r} and every command that names "
             f"{declared!r} will address nothing")

    # ---- 5a. a DATASET source must not be a NOTEBOOK -------------------
    #
    # `karthikeyanv2k/lm44m-pretrain-data` is the Phase-2 corpus-building
    # NOTEBOOK. The P6 kernel originally declared it in `dataset_sources`,
    # which is the wrong namespace: `kaggle datasets files` on it answers
    # 403, and `kaggle datasets create` with that slug answers "the
    # requested title is already in use by a notebook" - a message that
    # blames the TITLE when the real problem is the SLUG. Two 3 GB uploads
    # were spent discovering that.
    #
    # This check is OFFLINE and free: it compares the declared dataset
    # slugs against the notebook's own declared `kernel_sources` and
    # against a hard-coded list of the corpus-building kernels, so the
    # wrong-namespace mistake cannot ship even before the remote check.
    NOTEBOOK_ONLY_SLUGS = {
        "karthikeyanv2k/lm44m-pretrain-data",   # the Phase-2 corpus kernel
        "karthikeyanv2k/lm44m-s2",               # the Phase-2 training kernel
        "karthikeyanv2k/lm44m-relay",            # the P3 relay kernel
    }
    for s in sorted(srcs):
        if s in NOTEBOOK_ONLY_SLUGS:
            fail(f"the kernel declares the dataset source {s}, but that "
                 f"slug is a NOTEBOOK, not a dataset - Kaggle will mount "
                 f"nothing. Use the dataset slug instead.")
    for s in (meta.get("kernel_sources") or []):
        if s in srcs:
            fail(f"the slug {s} is declared as BOTH a dataset and a "
                 f"kernel source - one of the two is wrong")

    # ---- 5b. the declared datasets must EXIST and hold the right files --
    #
    # The metadata check above only proves that the SLUG STRING is present.
    # `karthikeyanv2k/lm44m-pretrain-data` does not exist on Kaggle at all
    # - not on this account, not on any of the other three - so the kernel
    # would have mounted no corpus and died on `assert tok_hits`. And
    # `p4-craft-ckpts` does exist but holds the checkpoint as
    # `craft_ckpt.pt`, not as `lm126m_craft/ckpt.pt`, which is what the
    # notebook globbed for. Both were invisible to this gate because the
    # gate read the report instead of the artefact.
    #
    # This check needs the network, so it is opt-in with --remote. The
    # gate ALWAYS prints which datasets it expects, so a run without
    # --remote cannot be mistaken for a run with it.
    print("expected datasets:")
    for slug, files in EXPECTED_DATASETS.items():
        print(f"  {slug}  (accepts: {', '.join(files)})")
    if REMOTE:
        r = subprocess.run([sys.executable,
                            str(ROOT / "scripts" / "p6_dataset_check.py")],
                           capture_output=True, text=True)
        out = (r.stdout or "") + (r.stderr or "")
        for line in out.splitlines():
            print(f"  | {line}")
        if r.returncode != 0:
            fail("the REMOTE dataset check failed - the kernel would not "
                 "find its inputs. Run scripts/p6_dataset_check.py for the "
                 "detail.")
        else:
            notes.append("remote dataset check PASS")
    else:
        print("  (remote dataset check NOT RUN - pass --remote to verify "
              "that these datasets exist on Kaggle)")

    # ---- 6. the embedded set is IMPORT-CLOSED -------------------------
    # This is the check that was missing. The notebook is not a package: it
    # is a tree of files written with %%writefile. A module that is not
    # written here CANNOT be imported, even by a module that is. The 8-file
    # set that this replaced embedded eval/fast_sample.py and
    # scripts/p6_eval.py, both of which do `from cpt_bpe import BpeCodec`,
    # but never wrote train/cpt_bpe.py (which itself needs
    # train/ckpt_utils.py and eval/batchgen.py). The arms would have trained
    # and the generation read - the source of G1's PRIMARY metric - would
    # have died on Kaggle with ModuleNotFoundError.
    #
    # The closure is computed from the ACTUAL notebook, with an AST scan of
    # every embedded file, so it cannot rot as the source changes.
    local: dict[str, str] = {}
    for d in ("model", "train", "eval", "scripts", "data"):
        dd = ROOT / d
        if not dd.is_dir():
            continue
        for py in sorted(dd.glob("*.py")):
            local[py.stem] = f"{d}/{py.name}"
            local[f"{d}.{py.stem}"] = f"{d}/{py.name}"

    def imports_of(repo_path: str) -> set[str]:
        try:
            tree = ast.parse((ROOT / repo_path).read_text(encoding="utf-8"))
        except SyntaxError as e:
            fail(f"{repo_path}: cannot be parsed as python ({e})")
            return set()
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    found.add(a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:      # relative import - not applicable here
                    continue
                if node.module:
                    found.add(node.module)
        return found

    for rel in sorted(embedded):
        # the destination path inside the notebook is the repo path here,
        # but resolve it anyway so the check survives a destination rename
        repo_rel = next((k for k, v in EXPECTED_FILES.items() if v == rel), rel)
        if not (ROOT / repo_rel).exists():
            continue
        for name in sorted(imports_of(repo_rel)):
            target = local.get(name)
            if target is None:
                continue                    # a library, not a repo module
            if target not in embedded:
                fail(f"the notebook embeds {repo_rel}, which imports "
                     f"'{name}' ({target}), but {target} is NOT embedded - "
                     f"the generation read would die with ModuleNotFoundError")
            else:
                notes.append(f"import closed: {repo_rel} -> {name} ({target})")

    # ---- the trainer's own gate ----
    if "trainer selftest FAILED" not in all_src:
        fail("the notebook does not assert the trainer selftest")
    if "'--selftest'" not in all_src:
        fail("the notebook does not run the trainer selftest")

    print(f"P6 push check: {len(nb['cells'])} notebook cells, "
          f"{len(embedded)} embedded sources")
    for n in notes:
        print(f"  ok  {n}")
    if failures:
        print()
        for f in failures:
            print(f"  FAIL {f}")
        print(f"\nP6 PUSH CHECK FAILED ({len(failures)} problems)")
        sys.exit(1)
    print("\nP6 PUSH CHECK PASS")


if __name__ == "__main__":
    main()
