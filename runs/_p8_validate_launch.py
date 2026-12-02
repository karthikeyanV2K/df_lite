"""VALIDATE THE P8 LAUNCH PATH before a 7-hour GPU wait.

    python runs/_p8_validate_launch.py

WHY THIS EXISTS
---------------
The P8 kernel runs for ~6.85 GPU-hours and only then does the read phase.
If the read phase has a typo in a command line - a flag that does not
exist, a script that cannot be imported, a syntax error in a cell - the
whole run is spent and it fails at the very end, on the owner's time.

Three things are checked here, all statically, in seconds:

  1. EVERY CELL COMPILES.  The cells are Python source; a syntax error in
     one of them is a failure that costs the entire run.

  2. EVERY COMMAND'S FLAGS EXIST.  Each command the kernel runs is
     resolved to its target script, the flags are extracted from the cell's
     AST (not from a regex over the text), and the target script is asked
     for its real option list with `--help`.  A flag the script does not
     accept is a failure here, not at hour 7.

  3. THE BUNDLE'S MANIFEST MATCHES ITS FILES.  The bundle is what the
     browser path actually runs; a manifest that does not match its bytes
     would abort the run in the kernel (which is the right behaviour, but
     it should be caught HERE).

This script can and does fail: the self-test at the end deliberately
invents a bad flag and a broken cell and asserts that both are caught.
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_p8_kaggle_notebook as builder  # noqa: E402
ARM_SOURCES = builder.ARM_SOURCES

# The two arms. P8 is the restarted cosine; P8c is the constant-floor
# control (P8C_PREREG.json). They differ in exactly one place - the
# trainer - and this gate checks that difference as well as everything
# else, because "the same trainer" is a fact only if it is CHECKED.
ARM = "p8"
ARMS = {
    "p8": {
        "bundle": ROOT / "kaggle" / "push_p8_bundle",
        "notebook": ROOT / "kaggle" / "push_p8" / "p8_continue.ipynb",
        "trainer": "train/pretrain.py",
        "ckpt_prefix": "craft61k_",
        "lr": "6e-4",
        "schedule": None,
    },
    "p8c": {
        "bundle": ROOT / "kaggle" / "push_p8c_bundle",
        "notebook": ROOT / "kaggle" / "push_p8c" / "p8_continue.ipynb",
        "trainer": "train/pretrain_const.py",
        "ckpt_prefix": "const61k_",
        "lr": "6e-5",
        "schedule": "const_floor",
    },
}

# Modules that are stdlib or third-party on the Kaggle image: an import of
# one of these needs no shipped file. Everything else a shipped script
# imports must BE a shipped file - this is the check that was missing when
# train/ckpt_utils.py and eval/batchgen.py were not shipped and BOTH arms
# died at the read phase AFTER training had already cost ~9.5 GPU-h.
_KNOWN = {
    "torch", "numpy", "json", "math", "os", "sys", "time", "pathlib",
    "argparse", "hashlib", "re", "random", "subprocess", "shutil",
    "collections", "itertools", "typing", "functools", "dataclasses",
    "contextlib", "abc", "io", "gc", "warnings", "urllib", "threading",
    "socket", "unicodedata", "tokenizers", "safetensors", "tqdm",
    "matplotlib", "pandas", "zlib", "struct", "pickle", "tempfile",
    "traceback", "importlib", "textwrap", "statistics", "datetime", "copy",
    "weakref", "logging", "unittest", "fractions", "decimal", "csv",
    "heapq", "bisect", "array", "enum", "platform", "psutil", "pyarrow",
    "transformers", "sentencepiece", "http", "ssl", "base64", "glob",
    "types", "inspect", "operator", "string", "uuid", "zipfile", "tarfile",
    "errno", "signal", "atexit", "math",
}

PASSED = 0
FAILED = 0


def check(cond: bool, what: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  FAIL  {what}")


# --------------------------------------------------------------------------
# the cells
# --------------------------------------------------------------------------
def load_cells() -> list[str]:
    ns: dict = {}
    src = (ARMS[ARM]["bundle"] / "cells.py").read_text(encoding="utf-8")
    exec(compile(src, "cells.py", "exec"), ns)
    return list(ns["CELLS"])


def load_notebook_cells() -> list[str]:
    """The NOTEBOOK's cells - which are NOT the bundle's cells.

    The bundle copies its source files with shutil, so its paths are always
    absolute and always fine. The notebook writes them with %%writefile, and
    a relative destination there is fatal. Both launch paths must be
    checked, and they are different files.
    """
    nb = json.loads(ARMS[ARM]["notebook"].read_text(encoding="utf-8"))
    out: list[str] = []
    for c in nb.get("cells", []):
        src = c.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        out.append(src)
    return out


def list_strings(node: ast.AST) -> list[str]:
    if isinstance(node, ast.List):
        return [e.value for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def resolve(node: ast.AST, assigns: dict[str, list[str]],
            alias: dict[str, str]) -> list[str]:
    """Resolve an expression to the string constants it carries."""
    if isinstance(node, ast.List):
        return list_strings(node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return resolve(node.left, assigns, alias) + resolve(node.right, assigns, alias)
    if isinstance(node, ast.Name):
        name = alias.get(node.id, node.id)
        return assigns.get(name, [])
    return []


def commands_in(cell: str) -> dict[str, list[str]]:
    """Map target-script -> the flags the cell passes to it.

    The commands are found by AST, not by text search, so a flag mentioned
    in a comment or in a docstring cannot be mistaken for a real argument.
    """
    tree = ast.parse(cell)
    assigns: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.List)):
            assigns[node.targets[0].id] = list_strings(node.value)

    # `run_ddp(args, tag)` binds the name `args` to the list that is
    # actually passed. Resolve that alias.
    alias: dict[str, str] = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "run_ddp" and node.args
                and isinstance(node.args[0], ast.Name)):
            alias["args"] = node.args[0].id

    out: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else (
            func.attr if isinstance(func, ast.Attribute) else "")
        if name not in ("Popen", "call", "run"):
            continue
        if not node.args:
            continue
        vals = resolve(node.args[0], assigns, alias)
        scripts = [v for v in vals
                   if v.endswith(".py") and "/" in v]
        if not scripts:
            continue
        flags = [v for v in vals if v.startswith("--")]
        for s in scripts:
            out.setdefault(s, [])
            for f in flags:
                if f not in out[s]:
                    out[s].append(f)
    return out


def script_options(script: str) -> set[str]:
    """The real option list of a script, from its own --help."""
    p = subprocess.run([sys.executable, str(ROOT / script), "--help"],
                       cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=600)
    out = (p.stdout or "") + (p.stderr or "")
    import re
    return set(re.findall(r"--[A-Za-z0-9][A-Za-z0-9_-]*", out))


# --------------------------------------------------------------------------
def main() -> int:
    global ARM
    if len(sys.argv) > 1 and sys.argv[1].startswith("--arm="):
        ARM = sys.argv[1].split("=", 1)[1]
    if ARM not in ARMS:
        print(f"unknown arm {ARM!r}; expected one of {sorted(ARMS)}")
        return 2
    a = ARMS[ARM]
    BUNDLE = a["bundle"]

    print("=" * 84)
    print(f"{ARM.upper()} LAUNCH VALIDATION")
    print("=" * 84)

    cells = load_cells()
    check(len(cells) == 6,
          f"the bundle carries the 6 registered cells (got {len(cells)})")

    # 1. every cell compiles
    for i, c in enumerate(cells):
        try:
            ast.parse(c)
            check(True, f"cell {i} parses")
        except SyntaxError as e:
            check(False, f"cell {i} has a syntax error: {e}")

    # 2. every command's flags exist
    all_commands: dict[str, set[str]] = {}
    for i, c in enumerate(cells):
        cmds = commands_in(c)
        if cmds:
            print(f"  cell {i}: " + ", ".join(
                f"{s} ({len(f)} flags)" for s, f in sorted(cmds.items())))
        for script, flags in cmds.items():
            all_commands.setdefault(script, set()).update(flags)

    # 2b. every %%writefile destination must be ABSOLUTE and under BASE.
    # A notebook cell runs with the working directory set to /kaggle/working,
    # so a relative destination dies with FileNotFoundError. This is not
    # hypothetical: P8's first launch failed exactly this way, 9 seconds in.
    BASE = "/kaggle/working/dflite"
    nb_cells = load_notebook_cells()
    # the setup cell creates its directories RELATIVE to BASE, so the
    # check has to look at the tuple it loops over, not at BASE-prefixed
    # literals.
    setup = nb_cells[1]
    m = re.search(r"for d in \(([^)]*)\)", setup)
    created = set(re.findall(r"'([^']+)'", m.group(1))) if m else set()
    check(bool(created), "the setup cell has a directory-creation loop")
    n_writefile = 0
    for i, c in enumerate(nb_cells):
        for m2 in re.finditer(r"%%writefile\s+(\S+)", c):
            n_writefile += 1
            dest = m2.group(1)
            check(dest.startswith("/"),
                  f"notebook cell {i}: %%writefile destination is absolute "
                  f"({dest})")
            check(dest.startswith(BASE + "/"),
                  f"notebook cell {i}: %%writefile destination is under BASE "
                  f"({dest})")
            rel = dest[len(BASE) + 1:]
            parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
            check(parent in created or parent.split("/")[0] in created,
                  f"notebook cell {i}: the setup cell creates '{parent}' "
                  f"(it creates {sorted(created)})")
    check(n_writefile == len(ARM_SOURCES[ARM]),
          f"the notebook writes all {len(ARM_SOURCES[ARM])} source files "
          f"(found {n_writefile})")
    check(not any("%%writefile" in c for c in cells),
          "the bundle's cells contain no %%writefile (it copies files "
          "directly, so its paths are absolute by construction)")

    # 2b-2. THE IMPORT GRAPH CLOSES. Every module a shipped script imports
    # must be stdlib/third-party ON THE KAGGLE IMAGE or BE a shipped file.
    # This is the check that did not exist when BOTH arms reached step
    # 61,035 and then died: scripts/p8_read.py imports train/cpt_bpe.py,
    # which imports ckpt_utils and batchgen, and neither file was shipped.
    # Training was complete; the read could not start. ~9.5 GPU-h per arm
    # sat in a kernel output folder instead of a published dataset.
    SEARCH_DIRS = [ROOT, ROOT / "train", ROOT / "eval", ROOT / "scripts"]
    shipped_rel = set(ARM_SOURCES[ARM])

    def resolve_local(mod: str) -> str | None:
        """Map a module name to its file, the way the kernel resolves it."""
        cand = [ROOT / (mod.replace(".", "/") + ".py")]
        cand += [d / (mod.split(".")[0] + ".py") for d in SEARCH_DIRS[1:]]
        for c in cand:
            if c.exists():
                return c.relative_to(ROOT).as_posix()
        return None

    for rel in sorted(shipped_rel):
        src = (ROOT / rel).read_text(encoding="utf-8")
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            check(False, f"{rel} parses (SyntaxError: {e})")
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 \
                    and node.module:
                names = [node.module]
            for m in names:
                top = m.split(".")[0]
                if top in _KNOWN or top == "__future__":
                    continue
                got = resolve_local(m)
                check(got is not None and got in shipped_rel,
                      f"{rel} imports '{m}' -> shipped as {got}")

    # 2c. THE READ MUST BE TIED TO THE TARGET STEP.
    # A session that stops short (the free GPU session is capped) holds an
    # INTERMEDIATE checkpoint. Reading it would produce a number that is not
    # P8's result and would publish it under P8's name. So the read cell
    # must be conditional on the final step, and the two read commands must
    # be INSIDE that conditional.
    read_src = cells[3]
    # the cells are SUBSTITUTED, so the target step appears as the number
    check(re.search(r"if final_step != \d+:", read_src) is not None,
          "the read cell skips the read when the session missed the target")
    check("READ_PHASE_DONE" in read_src,
          "the read cell records whether the read ran")
    tree = ast.parse(read_src)
    guarded = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            src = ast.unparse(node.test)
            if "READ_PHASE_DONE" in src or "final_step" in src:
                body = ast.unparse(node.body)
                if "p8_read.py" in body and "p3_eval.py" in body:
                    guarded = True
    check(guarded,
          "both read commands are inside the target-step conditional")

    # 2d. A CONTINUATION session must resume from the published checkpoint
    # with BOTH RNG states, and the file names must map to the trainer's
    # own names (the dataset export prefixes them).
    inp_src, train_src = cells[1], cells[2]
    check(f"{a['ckpt_prefix']}ckpt.pt" in inp_src,
          "the input cell accepts a continuation checkpoint")
    check("RESUME_IS_CONTINUATION" in inp_src,
          "the input cell distinguishes a continuation from the registered "
          "start")
    check(re.search(r"45000 < resume_meta\['step'\] < \d+", train_src)
          is not None,
          "a continuation must be strictly between the start and the target")
    check("def trainer_name(" in train_src,
          "the resume copy maps the exported names to the trainer's names")
    for n in (f"{a['ckpt_prefix']}rng_rank0.pt",
              f"{a['ckpt_prefix']}rng_rank1.pt"):
        check(n in inp_src, f"the input cell accepts {n}")

    # 2d-2. THE ARM'S OWN SCHEDULE. This is the check that stops the two
    # arms from being confused with each other: the constant-floor control
    # must ask for --lr 6e-5 and --lr_schedule const_floor, and the
    # restarted cosine must ask for --lr 6e-4 and NOTHING else.
    check(f"'{a['lr']}'" in train_src,
          f"the trainer is called with --lr {a['lr']}")
    if a["schedule"]:
        check(f"'--lr_schedule', '{a['schedule']}'" in train_src,
              f"the trainer is called with --lr_schedule {a['schedule']}")
    else:
        check("--lr_schedule" not in train_src,
              "the restarted-cosine arm does NOT pass --lr_schedule")
    check(a["trainer"] in train_src,
          f"the arm runs its own trainer ({a['trainer']})")
    check(a["trainer"] in nb_cells[0] or
          any(a["trainer"] in c for c in nb_cells),
          f"the notebook writes {a['trainer']}")

    # 2e. THE PUBLISHED SLUG MUST FOLLOW THE AMBIENT ACCOUNT. A session
    # that runs on a family account cannot create a dataset under the
    # owner's slug, and a hard-coded slug would make the publish fail (or,
    # worse, publish under the wrong owner).
    pub_src = cells[5]
    check("ambient_account()" in pub_src,
          "the publish cell derives the account it is publishing as")
    check("'id': f'{ACCT}/{SLUG}'" in pub_src,
          "the published dataset id is built from the ambient account")

    known = {
        a["trainer"]: ROOT / a["trainer"],
        "scripts/p8_read.py": ROOT / "scripts" / "p8_read.py",
        "eval/p3_eval.py": ROOT / "eval" / "p3_eval.py",
    }
    for script, flags in sorted(all_commands.items()):
        check(script in known,
              f"the kernel calls a script this check knows: {script}")
        if script not in known:
            continue
        opts = script_options(script)
        check(bool(opts), f"{script} --help printed its options")
        for f in sorted(flags):
            check(f in opts, f"{script} accepts {f}")
        print(f"  {script}: {len(flags)} flag(s) checked against "
              f"{len(opts)} real option(s)")

    # the flags that matter most, spelled out so a rename cannot pass
    # silently
    must = {
        a["trainer"]: ["--steps", "--resume", "--lr", "--warmup",
                       "--batch_size", "--accum", "--n_layer",
                       "--n_head", "--n_embd", "--block_size",
                       "--seed", "--tokenizer", "--max_minutes",
                       "--device", "--data", "--out", "--z_loss",
                       "--weight_decay", "--grad_clip"],
        "scripts/p8_read.py": ["--ckpt-old", "--ckpt-new", "--tokenizer",
                               "--val_bin", "--out", "--device", "--max_new",
                               "--prompts", "--seed", "--wide_windows"],
        "eval/p3_eval.py": ["--ckpts", "--data", "--tokenizer", "--limit",
                            "--batch_size", "--max_new", "--stop_all_newlines",
                            "--device", "--out"],
    }
    for script, flags in must.items():
        used = all_commands.get(script, set())
        for f in flags:
            check(f in used, f"{script} is called with {f}")

    # 3. the bundle's manifest matches its bytes
    man = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    for name, rec in man["files"].items():
        p = BUNDLE / name
        check(p.exists(), f"bundle file present: {name}")
        if not p.exists():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        check(h == rec["sha256"], f"bundle file's sha256 matches: {name}")

    # the bundle must carry a source for every source the notebook embeds
    dests = {rec.get("dest") for rec in man["files"].values()
             if rec.get("dest")}
    for rel in ("model/gpt.py", a["trainer"], "train/cpt_bpe.py",
                "eval/fast_sample.py", "eval/p3_eval.py",
                "scripts/p6_eval.py", "scripts/p8_read.py"):
        check(rel in dests, f"the bundle carries {rel}")

    # ---- the SELF-TEST: this gate must be able to FAIL
    print()
    print("  self-test: a deliberately broken cell and a bogus flag")
    bad_cell = "def f(:\n    pass\n"
    try:
        ast.parse(bad_cell)
        caught = False
    except SyntaxError:
        caught = True
    check(caught, "a syntactically broken cell is caught")

    bogus = commands_in("import subprocess\n"
                        "subprocess.run([sys.executable, 'scripts/p8_read.py',\n"
                        "                '--not_a_real_flag', 'x'])\n")
    check(bool(bogus.get("scripts/p8_read.py")),
          "the AST walk finds the command")
    check("--not_a_real_flag" in bogus.get("scripts/p8_read.py", []),
          "the AST walk extracts the flag")
    opts = script_options("scripts/p8_read.py")
    check("--not_a_real_flag" not in opts,
          "a flag the script does not accept is caught")

    # and the self-test for the path bug that actually happened
    relative = "%%writefile model/gpt.py\nx = 1\n"
    found = re.search(r"%%writefile\s+(\S+)", relative)
    check(bool(found) and not found.group(1).startswith("/"),
          "a relative %%writefile destination is detected")

    # and the self-test for the arm confusion: a cell that asks for the
    # WRONG schedule must be caught by the arm's own check.
    wrong = "cmd_args = ['--lr', '6e-5']"
    if a["schedule"]:
        check(f"'--lr_schedule', '{a['schedule']}'" not in wrong,
              "a cell without --lr_schedule fails the constant-floor arm's "
              "schedule check")
    else:
        check("--lr_schedule" not in wrong,
              "a cell without --lr_schedule passes the cosine arm's "
              "schedule check")

    print()
    print(f"{PASSED} passed, {FAILED} failed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
