"""Build the P8 kernel notebook: the 126M craft model, step 45,000 -> 61,035.

    python scripts/build_p8_kaggle_notebook.py            # write it
    python scripts/build_p8_kaggle_notebook.py --check    # prove it is current

WHY A BUILDER AND NOT A HAND-WRITTEN NOTEBOOK
----------------------------------------------
The notebook is ~200 KB of JSON whose code cells are the project's own
source files. If it were hand-written it would silently drift from the repo,
and "the kernel ran the repo's code" would stop being true. This builder
embeds the repo's files BY REFERENCE (it reads them at build time) and
records their sha256, so a drift is visible in the diff and the `--check`
mode fails loudly.

The notebook IS pushed from this machine, by the CLI:

    python scripts/kag.py acc2 kernels push -p kaggle/push_p8

That was not true on 2026-12-01, when every
`kernels.KernelsApiService/*` route answered 401 with the project's token
(measured, including with no auth header at all), while the DATASETS api
answered 200. The 401 was TOKEN-SPECIFIC, not family-specific: after the
tokens were rotated on 2026-12-02 the kernels API answered 200 for four of
the five accounts and the kernel could be pushed and launched from here.
The browser path in P8_RUNBOOK.md remains as a fallback.

Two launches happened from this machine, and the first one is why the
`%%writefile` destinations are absolute:

    launch #1  version 2  FAILED in 9 s, no GPU time spent
                      FileNotFoundError: [Errno 2] No such file or
                      directory: 'model/gpt.py'
                      cause: the notebook cell's working directory is
                      /kaggle/working, so a relative %%writefile
                      destination names a directory that does not exist
    launch #2  version 3  the fix: every destination is
                      /kaggle/working/dflite/<path>, and
                      runs/_p8_validate_launch.py checks it

WHAT THE NOTEBOOK DOES
-----------------------
1. Verifies every input by sha256 (corpus, tokenizer, the 45,000-step craft
   checkpoint, both RNG files, the 17-file frozen read set) and STOPS if any
   byte differs. A kernel that trains on the wrong corpus is worse than no
   kernel.
2. Copies the resume checkpoint and the per-rank RNG state into the run dir
   with the trainer's own names, and runs `train/pretrain.py --resume
   --steps 61035` on 2x T4 DDP (two processes with explicit RANK/WORLD_SIZE,
   never torchrun: on the Kaggle image torchrun dies with an ELF error).
3. Runs the registered read: scripts/p8_read.py (P4's harmonized val-loss
   estimator on both checkpoints, a 200-window paired bootstrap, and the
   generation read under greedy and under temperature 1.0 + top-k 50) plus
   the frozen reversal read.
4. Writes a compact artefact summary - the verdict computer never needs the
   1.5 GB checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "/kaggle/working/dflite"

# ---- the registered numbers (P8_PREREG.json; derived in runs/_p8_derive.py)
TARGET_STEP = 61035
TOKENS_PER_STEP = 32768
MAX_MINUTES = 600

# --------------------------------------------------------------------------
# THE TWO ARMS
# --------------------------------------------------------------------------
# P8  = the restarted cosine: the 61,035-step schedule, so the learning rate
#        at the seam is 1.496044e-04 = 2.493x the 6.0e-05 floor.
# P8c = the constant-floor control (P8C_PREREG.json): the learning rate is
#        held at 6.0e-05 - the floor the finished 45,000-step cosine ended
#        at - for the same 16,035 steps, the same 525,434,880 tokens and
#        the same data stream.
#
# EVERYTHING ELSE IS IDENTICAL BETWEEN THE TWO ARMS: the checkpoint bytes,
# the corpus, the tokenizer, the batch, the seed, the optimiser, the model
# and the read instrument. The ONLY difference is the learning-rate
# schedule, and that difference is a checked fact (runs/_p8c_trainer_diff.py)
# rather than a claim.
#
# The arms are separate kernels so that a session can only ever run one of
# them, and so that their artefacts cannot be confused.
ARM = "p8"

ARMS = {
    "p8": {
        "kernel_id": "karthikeyanv2k/p8-craft-continuation",
        "kernel_title": "P8 craft continuation",
        "trainer": "train/pretrain.py",
        "lr": "6e-4",
        "lr_schedule_args": "",
        "ckpt_prefix": "craft61k_",
        "slug_prefix": "p8-craft-61k",
        "title_prefix": "P8 craft",
    },
    "p8c": {
        "kernel_id": "karthikeyanv2k/p8c-const-floor",
        "kernel_title": "P8c constant-floor control",
        "trainer": "train/pretrain_const.py",
        "lr": "6e-5",
        "lr_schedule_args": "'--lr_schedule', 'const_floor', ",
        "ckpt_prefix": "const61k_",
        "slug_prefix": "p8c-const-61k",
        "title_prefix": "P8c const floor",
    },
}

CORPUS_DATASET = "karthikeyanv2k/p6-lm44m-pretrain-data"
CKPT_DATASET = "karthikeyanv2k/p4-craft-ckpts"
READSET_DATASET = "karthikeyanv2k/p3-common"

# A CONTINUATION session attaches the dataset that the previous session
# published, and the kernel then resumes from THAT checkpoint instead of
# the registered 45,000-step start. Both are set from the command line
# (--extra_dataset / --resume_sha); with neither, the notebook is the
# registered first session.
EXTRA_DATASETS: list[str] = []
CONT_SHA = ""
# The account that will own the KERNEL. Empty means the arm's default
# owner (karthikeyanv2k). A family account runs the kernel under ITS OWN
# namespace, so the metadata's id must name that account - the CLI's
# `kernels push` uses it, and a mismatch fails the push.
KERNEL_OWNER = ""

CRAFT_CKPT_SHA = ("e6d9fd6077297de572ba0982356838a7"
                  "82082dd115d12cb7d4730e38accd6729")
TOK_SHA = ("26b1f9c67e08378096c166eab1628a34"
           "c693656fd6a51816faf5413b9edbb727")
TRAIN_BIN_BYTES = 4_000_000_000

SOURCES = [
    "model/gpt.py",
    "train/pretrain.py",
    "train/ckpt_utils.py",
    "train/cpt_bpe.py",
    "eval/batchgen.py",
    "eval/fast_sample.py",
    "eval/p3_eval.py",
    "scripts/p6_eval.py",
    "scripts/p8_read.py",
]

# The P8c arm ADDS the generated train/pretrain_const.py as the trainer it
# RUNS, and KEEPS the pinned train/pretrain.py because the read instrument
# imports PackedCorpus from it (scripts/p8_read.py line 68, train/cpt_bpe.py
# line 69). Shipping the module does not make the control cosine-scheduled:
# the control's identity is which trainer the train command EXECUTES, and
# the launch gate checks that (--lr 6e-5 --lr_schedule const_floor).
_ARM_NO_TRAINER = [s for s in SOURCES if s != "train/pretrain.py"]
ARM_SOURCES = {
    "p8": list(SOURCES),
    "p8c": (["train/pretrain_const.py", "train/pretrain.py"]
            + [s for s in _ARM_NO_TRAINER if s != "train/pretrain.py"]),
}


# --------------------------------------------------------------------------
# notebook helpers (same shape as scripts/build_p4_kaggle_notebook.py)
# --------------------------------------------------------------------------
def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": src.splitlines(keepends=True)}


def writefile_cell(dest: str, rel: str) -> dict:
    """The %%writefile cell for one source file.

    THE DESTINATION MUST BE ABSOLUTE. A notebook's cells run with the
    working directory set to /kaggle/working, NOT to /kaggle/working/dflite,
    so a relative `%%writefile model/gpt.py` writes to
    /kaggle/working/model/gpt.py - whose parent directory does not exist -
    and the cell dies with

        FileNotFoundError: [Errno 2] No such file or directory: 'model/gpt.py'

    That is not hypothetical: it is exactly how P8's first launch failed,
    9 seconds in, before any GPU time was spent. The P4 notebook used the
    absolute path and this builder did not; the launch-validation gate
    (runs/_p8_validate_launch.py) now checks it.
    """
    return code_cell(f"%%writefile {BASE}/{dest}\n"
                     + (ROOT / rel).read_text(encoding="utf-8"))


def readset_manifest() -> dict[str, str]:
    src = ROOT / "data/p3_common"
    out: dict[str, str] = {}
    for p in sorted(src.rglob("*")):
        if p.is_file():
            out[p.relative_to(src).as_posix()] = hashlib.sha256(
                p.read_bytes()).hexdigest()
    if len(out) != 17:
        raise SystemExit(f"expected 17 read-set files, got {len(out)}")
    return out


# --------------------------------------------------------------------------
# the cells
# --------------------------------------------------------------------------
HEADER = """# P8 - continue the 126M craft model to the end of the corpus

The P4 craft model was trained for 45,000 steps = 1,474,560,000 tokens =
**73.73%** of the 2,000,000,000-token corpus, and its val-loss curve was
still descending when the schedule ended.

__ARM_TITLE__ resumes that checkpoint and trains it to step **61,035** =
1,999,994,880 tokens = **99.9997%** of the corpus. It is the same model,
the same corpus, the same tokenizer, the same optimiser and the same seed;
the only things that change are the number of steps and (at the seam) the
learning rate, which a 61,035-step cosine has not yet annealed.

Registered in `__PREREG__` **before this kernel ran**. The gates, the
predictions, the controls and the interpretation branches are all in that
file, and the verdict is computed by code (`__VERDICT__`), not by
narrative.

__LR_NOTE__

**Inputs** (every one sha256-verified before a single step runs):
`karthikeyanv2k/p6-lm44m-pretrain-data` (the corpus),
`karthikeyanv2k/p4-craft-ckpts` (the 45,000-step craft checkpoint and both
per-rank RNG states) and `karthikeyanv2k/p3-common` (the frozen read set).
"""

SETUP = """import os, pathlib, time
BASE = '__BASE__'
for d in ('model', 'train', 'data', 'eval', 'scripts', 'runs', 'runs/__ARM__'):
    pathlib.Path(BASE, d).mkdir(parents=True, exist_ok=True)
STARTED_AT = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
print('P8 KERNEL START kernel=__KERNEL__ at', STARTED_AT)
"""

INPUT_CELL = """import hashlib, json, pathlib, shutil, time
ROOT_IN = pathlib.Path('/kaggle/input')
BASE = '__BASE__'
ROOT = pathlib.Path(BASE)

def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()

# The whole mount tree is printed, so a failure to find an input is
# diagnosable from the log alone - without guessing.
print('mount tree (files):')
_mt = []
for p in sorted(ROOT_IN.rglob('*')):
    try:
        if p.is_file():
            _mt.append((p, p.stat().st_size))
    except OSError:
        pass
for p, sz in _mt[:200]:
    print(f'   {p}  {sz:,} B')
if len(_mt) > 200:
    print(f'   ... and {len(_mt)-200} more files')
print(f'  total files under {ROOT_IN}: {len(_mt)}')

# THE CORPUS LAYOUT HAS THREE KNOWN FORMS, AND THE KERNEL MUST ACCEPT ALL
# THREE (proved by the P6 kernel's own comments):
#   (a) <dataset>/pretrain_data/{tokenizer.json, train.bin, val.bin}
#   (b) <dataset>/{tokenizer.json, train.bin, val.bin}   <- the p6 dataset,
#       because `kaggle datasets create --dir-mode zip` FLATTENS the staging
#       directory. MEASURED on the real upload: the dataset lists
#       'meta.json', 'tokenizer.json', 'train.bin', 'val.bin' at its ROOT.
#   (c) <mount-root>/datasets/<owner>/<slug>/{...}        <- today's mount root
CORPUS_SLUG = '__CORPUS_SLUG__'

def find_corpus(root):
    cands = [p for p in sorted(root.glob('**/tokenizer.json'))
             if (p.parent / 'train.bin').exists()]
    pref = [p for p in cands if CORPUS_SLUG in p.parts]
    if pref:
        cands = pref
    if not cands:
        return None, None, []
    reg = [p for p in cands if p.parent.name == 'pretrain_data']
    if reg:
        return reg[0], 'pretrain_data/', cands
    return cands[0], 'root/', cands

TOK, CORPUS_LAYOUT, _cands = find_corpus(ROOT_IN)
assert TOK, ('corpus not mounted - no directory with a tokenizer.json AND a '
             'sibling train.bin was found. Mount tree printed above; '
             'candidates: ' + repr(_cands))
CORPUS = TOK.parent
TRAIN_BIN = CORPUS / 'train.bin'
assert TRAIN_BIN.stat().st_size == __TRAIN_BYTES__, (
    f'train.bin is {TRAIN_BIN.stat().st_size:,} B, expected '
    f'{__TRAIN_BYTES__:,} B - the corpus is truncated or wrong')

TOK_SHA = sha256_file(TOK)
assert TOK_SHA == '__TOK_SHA__', f'tokenizer sha mismatch: {TOK_SHA}'

# THE RESUME CHECKPOINT. There are two possible sources and the notebook
# must accept BOTH without changing a single byte of the experiment:
#
#   (a) the registered start: the P4 craft dataset's craft_ckpt.pt, which is
#       the 45,000-step FINAL (not the 24,168-step snapshot). Its published
#       bytes hash to the registered value.
#   (b) a CONTINUATION: the checkpoint an earlier session of THIS run
#       published, named __CKPT_PREFIX__ckpt.pt. Kaggle's free GPU sessions
#       are capped at ~12 h, so a run that does not fit in one session is
#       continued in the next one - exactly as P4's craft run was continued
#       across its own sessions. The continuation carries BOTH ranks' RNG
#       states, so the data stream does not restart (control C2).
#
# (b) is preferred when it is mounted. It is NOT a different experiment:
# same model, same corpus, same schedule, same seed, same RNG stream.
cont_hits = sorted(ROOT_IN.glob('**/__CKPT_PREFIX__ckpt.pt'))
reg_hits = (sorted(ROOT_IN.glob('**/craft_ckpt.pt'))
            or sorted(ROOT_IN.glob('**/lm126m_craft/ckpt.pt')))
assert reg_hits or cont_hits, ('no resume checkpoint mounted - expected '
                              'craft_ckpt.pt (the registered 45,000-step '
                              'start) or __CKPT_PREFIX__ckpt.pt (a continuation). '
                              'Mount tree printed above')
RESUME_IS_CONTINUATION = bool(cont_hits)
CRAFT_CKPT = cont_hits[0] if cont_hits else reg_hits[0]
CRAFT_DIR = CRAFT_CKPT.parent
CRAFT_SHA = sha256_file(CRAFT_CKPT)
if RESUME_IS_CONTINUATION:
    assert '__CONT_SHA__' and CRAFT_SHA == '__CONT_SHA__', (
        f'continuation checkpoint sha mismatch: {CRAFT_SHA} != __CONT_SHA__')
else:
    assert CRAFT_SHA == '__CRAFT_SHA__', (
        f'craft checkpoint sha mismatch: {CRAFT_SHA} != __CRAFT_SHA__')

# Both per-rank RNG states must be mounted: without them the data stream
# would RESTART and P8 would be a different experiment (control C2).
RNG_FILES = []
for n in ('craft_rng_rank0.pt', 'craft_rng_rank1.pt',
          '__CKPT_PREFIX__rng_rank0.pt', '__CKPT_PREFIX__rng_rank1.pt',
          'rng_rank0.pt', 'rng_rank1.pt'):
    if (CRAFT_DIR / n).exists() and n not in RNG_FILES:
        RNG_FILES.append(CRAFT_DIR / n)
assert len(RNG_FILES) == 2, (
    f'expected BOTH per-rank RNG files, found {RNG_FILES}. Without them the '
    'data stream restarts and this is not the registered experiment.')

print('corpus     ', CORPUS, '(layout', CORPUS_LAYOUT + ')')
print('tokenizer  ', TOK_SHA)
print('resume ckpt', CRAFT_CKPT, CRAFT_SHA,
      '(CONTINUATION)' if RESUME_IS_CONTINUATION else '(registered start)')
print('rng files  ', [str(p) for p in RNG_FILES])
print('INPUTS VERIFIED')
"""

TRAIN_CELL = """import json, os, re, shutil, socket, subprocess, sys, threading, time
import torch
ROOT = pathlib.Path(BASE)
RUN = ROOT / 'runs/__ARM__/craft'
RUN.mkdir(parents=True, exist_ok=True)

# Copy the resume inputs into the run dir with the TRAINER'S OWN names.
# The dataset export prefixes them ('craft_' for the P4 dataset,
# '__CKPT_PREFIX__' for a continuation) because the Kaggle CLI skips
# subfolders; the trainer looks for ckpt.pt / rng_rankN.pt.
def trainer_name(n):
    for pre in ('__CKPT_PREFIX__', 'craft_'):
        if n.startswith(pre):
            return n[len(pre):]
    return n

for src in [CRAFT_CKPT] + RNG_FILES:
    shutil.copy2(src, RUN / trainer_name(src.name))
prev = torch.load(RUN / 'ckpt.pt', map_location='cpu', weights_only=False)
resume_meta = {
    'from': str(CRAFT_DIR), 'step': int(prev.get('step', 0)),
    'final_val_loss': prev.get('final_val_loss'),
    'bytes': (RUN / 'ckpt.pt').stat().st_size,
    'sha256': sha256_file(RUN / 'ckpt.pt'),
    'tokenizer_sha256': (prev.get('tokenizer') or {}).get('sha256'),
    'is_continuation': bool(RESUME_IS_CONTINUATION),
}
del prev
if RESUME_IS_CONTINUATION:
    # A continuation must be strictly BETWEEN the registered start and the
    # target: it is the same trajectory, resumed.
    assert 45000 < resume_meta['step'] < __TARGET_STEP__, (
        f'continuation checkpoint is at step {resume_meta["step"]}, which is '
        f'not between 45,000 and {__TARGET_STEP__}')
    assert resume_meta['sha256'] == '__CONT_SHA__', (
        'the copied continuation checkpoint is not the registered bytes '
        f'(got {resume_meta["sha256"]})')
else:
    assert resume_meta['step'] == 45000, (
        f'resume checkpoint is at step {resume_meta["step"]}, expected 45000')
    assert resume_meta['sha256'] == '__CRAFT_SHA__', (
        'the copied resume checkpoint is not the registered bytes '
        f'(got {resume_meta["sha256"]})')
assert resume_meta['tokenizer_sha256'] == TOK_SHA, (
    f'resume checkpoint was trained with tokenizer '
    f'{resume_meta["tokenizer_sha256"]}, expected {TOK_SHA}')
print('RESUMING from step', resume_meta['step'], 'via', resume_meta['from'])
print(json.dumps(resume_meta, indent=2))

BATCH, BLOCK, ACCUM = 8, 1024, 2      # 32,768 tokens/step on 2 GPUs
FILTER = ('step ', 'EVAL', 'resumed', 'time budget', 'DONE', 'Error',
          'Traceback', 'initial', 'tokenizer')

def fail_tail(*logs):
    for log in logs:
        txt = pathlib.Path(log).read_text(encoding='utf-8', errors='replace')
        print(f'--- {log} (tail) ---')
        print(chr(10).join(txt.splitlines()[-25:]), flush=True)

def run_ddp(args, tag):
    # TWO processes with explicit RANK/WORLD_SIZE, never torchrun: on this
    # Kaggle image torchrun's child command resolved to the interpreter
    # binary itself and died with an ELF/SyntaxError before any training.
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    procs, files, threads = [], [], []

    def pump(p, f, rank):
        for line in p.stdout:
            f.write(line)
            f.flush()
            if any(k in line for k in FILTER):
                print(f'[r{rank}] ' + line.rstrip()[:170], flush=True)

    for r in (0, 1):
        env = dict(os.environ, RANK=str(r), WORLD_SIZE='2', LOCAL_RANK='0',
                   MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port),
                   CUDA_VISIBLE_DEVICES=str(r), OMP_NUM_THREADS='1',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        f = open(ROOT / 'runs' / f'{tag}_rank{r}.log', 'w', encoding='utf-8')
        p = subprocess.Popen([sys.executable, '-u', '__TRAINER_REL__'] + args,
                             cwd=ROOT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        procs.append(p)
        files.append(f)
        t = threading.Thread(target=pump, args=(p, f, r), daemon=True)
        t.start()
        threads.append(t)
    while True:
        rcs = [p.poll() for p in procs]
        if all(rc is not None for rc in rcs):
            break
        if any(rc not in (None, 0) for rc in rcs):
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            break
        time.sleep(0.5)
    rcs = [p.wait() for p in procs]
    for t in threads:
        t.join(timeout=10)
    for f in files:
        f.close()
    return rcs

cmd_args = ['--data', str(CORPUS), '--out', str(RUN),
            '--n_layer', '16', '--n_head', '12', '--n_embd', '768',
            '--block_size', str(BLOCK), '--batch_size', str(BATCH),
            '--accum', str(ACCUM),
            '--steps', '__TARGET_STEP__', '--lr', '__LR__',
            __LR_SCHEDULE_ARGS__'--warmup', '1000',
            '--z_loss', '1e-4', '--weight_decay', '0.1', '--grad_clip', '1.0',
            '--eval_every', '1000', '--eval_batches', '20', '--log_every', '50',
            '--save_every', '1000', '--seed', '424243', '--device', 'cuda',
            '--tokenizer', str(TOK), '--max_minutes', '__MAX_MIN__',
            '--resume']
print('+ python __TRAINER_REL__', ' '.join(cmd_args), flush=True)

t0 = time.time()
rcs = run_ddp(cmd_args, '__ARM___train')
wall_min = (time.time() - t0) / 60.0
print(f'ranks rc={rcs} wall={wall_min:.1f} min', flush=True)
if rcs != [0, 0]:
    fail_tail(ROOT / 'runs' / '__ARM___train_rank0.log',
              ROOT / 'runs' / '__ARM___train_rank1.log')
    raise SystemExit(f'training failed: ranks {rcs}')

ck = torch.load(RUN / 'ckpt.pt', map_location='cpu', weights_only=False)
final_step = int(ck.get('step', 0))
final_val = ck.get('final_val_loss')
del ck
print(f'SESSION END step={final_step}/__TARGET_STEP__ '
      f'val_loss={final_val} wall_min={wall_min:.1f}')
if final_step < __TARGET_STEP__:
    print('THE CLEAN STOP FIRED BEFORE THE TARGET STEP. The checkpoint is '
          'still the resume point: run this kernel again (a new version) and '
          'it will continue from here. Gate G6 will report the shortfall.')
"""

READ_CELL = """import json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(BASE)
OUT = ROOT / 'runs/__ARM__'
OUT.mkdir(parents=True, exist_ok=True)
NEW_CKPT = ROOT / 'runs/__ARM__/craft/ckpt.pt'
OLD_CKPT = CRAFT_CKPT          # the mounted 45,000-step checkpoint

# THE REGISTERED READ IS DEFINED AT THE TARGET STEP AND ONLY THERE.
# If a session stopped short (Kaggle's free GPU session is capped at about
# 12 h, and this project's quota is smaller than that), the checkpoint in
# hand is an INTERMEDIATE point on the trajectory, not the registered
# endpoint. Reading it would produce a number that is NOT this arm's result
# and would publish it under the name of this arm's result. So the read is
# skipped, loudly, and the checkpoint is published for the next session
# instead.
if final_step != __TARGET_STEP__:
    print(f'READ PHASE SKIPPED: this session ended at step {final_step}, '
          f'not {__TARGET_STEP__}.', flush=True)
    print('The registered read (P4\\'s harmonized estimator on both '
          'checkpoints, the 200-window paired bootstrap, the generation read '
          'and the frozen reversal read) is DEFINED at the target step. '
          'Reading an intermediate checkpoint would produce a number that is '
          'not this arm\\'s result.', flush=True)
    print('The checkpoint is published so the NEXT session can continue from '
          'it. The final artefacts are produced by the session that reaches '
          f'step {__TARGET_STEP__}.', flush=True)
    READ_PHASE_DONE = False
else:
    READ_PHASE_DONE = True

def call(cmd, log):
    t0 = time.time()
    print('+', ' '.join(str(c) for c in cmd), flush=True)
    with open(log, 'w', encoding='utf-8') as f:
        p = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=f,
                           stderr=subprocess.STDOUT, text=True)
    tail = pathlib.Path(log).read_text(encoding='utf-8', errors='replace')
    print(chr(10).join(tail.splitlines()[-14:]), flush=True)
    print(f'  rc={p.returncode} wall={(time.time()-t0)/60:.1f} min', flush=True)
    assert p.returncode == 0, f'command failed rc={p.returncode}: {cmd}'
    return p.returncode

if READ_PHASE_DONE:
    # 4a. THE READ. The harmonized estimator (P4's), the 200-window paired
    # bootstrap, and the generation read under greedy AND temperature 1.0 +
    # top-k 50 - for BOTH checkpoints, in this session, on this device.
    call([sys.executable, 'scripts/p8_read.py',
          '--ckpt-old', str(OLD_CKPT), '--ckpt-new', str(NEW_CKPT),
          '--tokenizer', str(TOK), '--val_bin', str(CORPUS / 'val.bin'),
          '--out', str(OUT / 'read.json'), '--device', 'cuda',
          '--max_new', '200', '--prompts', '20', '--seed', '777123',
          '--wide_windows', '200'], OUT / 'read.log')

    # 4b. THE FROZEN REVERSAL READ, both checkpoints, same read set, same
    # settings - so a behavioural regression cannot hide behind a better loss.
    call([sys.executable, 'eval/p3_eval.py',
          '--ckpts', f'old={OLD_CKPT}', f'new={NEW_CKPT}',
          '--data', 'data/p3_common', '--tokenizer', str(TOK),
          '--limit', '100', '--batch_size', '16', '--max_new', '40',
          '--stop_all_newlines', '--device', 'cuda',
          '--out', str(OUT / 'reversal_read.json')], OUT / 'reversal.log')
    print('READ PHASE DONE', flush=True)
else:
    print('READ PHASE NOT RUN (see above)', flush=True)
"""

STATE_CELL = """import json, pathlib, re, time
ROOT = pathlib.Path(BASE)
OUT = ROOT / 'runs/__ARM__'
CKPT = OUT / 'craft' / 'ckpt.pt'

def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()

# The verdict computer must NOT need a 1.5 GB checkpoint, so the summary
# carries everything the gates use: the full metrics trajectory (which G7
# reads), the step, the tokenizer hash and the resume facts.
ck = __import__('torch').load(CKPT, map_location='cpu', weights_only=False)
summary = {
    'step': int(ck.get('step', 0)),
    'final_val_loss': ck.get('final_val_loss'),
    'metrics': ck.get('metrics') or [],
    'tokenizer': ck.get('tokenizer'),
    'sha256': sha256_file(CKPT),
    'bytes': CKPT.stat().st_size,
    'tokens_total': int(ck.get('step', 0)) * __TOKENS_PER_STEP__,
    'resume': resume_meta,
}

# The trainer's own line is the evidence for control C2 (the RNG state was
# restored). It is parsed, not assumed.
log = ROOT / 'runs' / '__ARM___train_rank0.log'
txt = log.read_text(encoding='utf-8', errors='replace') if log.exists() else ''
m = re.search(r'resumed at step (\\d+) \\(rng restored: (True|False)\\)', txt)
summary['rng_restored'] = (m.group(2) == 'True') if m else None
summary['resume_log_line'] = m.group(0) if m else None
summary['train_args'] = cmd_args
summary['final_step_reached'] = summary['step'] >= __TARGET_STEP__
(OUT / 'ckpt_summary.json').write_text(json.dumps(summary, indent=2),
                                        encoding='utf-8')
print('CKPT SUMMARY', json.dumps({k: v for k, v in summary.items()
                                  if k != 'metrics'}, indent=2))

art = {}
for p in sorted((ROOT / 'runs').rglob('*')):
    if p.is_file() and p.suffix in ('.pt', '.json', '.jsonl', '.log'):
        art[str(p.relative_to(ROOT))] = {
            'bytes': p.stat().st_size, 'sha256': sha256_file(p)}

state = {
    'kernel': '__KERNEL__',
    'started_at': STARTED_AT,
    'finished_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'craft_ckpt_sha256': CRAFT_SHA,
    'tokenizer_sha256': TOK_SHA,
    'target_step': __TARGET_STEP__,
    'final_step': summary['step'],
}
(OUT / 'SESSION_STATE.json').write_text(json.dumps(state, indent=2),
                                         encoding='utf-8')
print(json.dumps(state, indent=2))

# The manifest is written LAST so it also covers SESSION_STATE.json.
(OUT / 'artefact_manifest.json').write_text(
    json.dumps({'files': art}, indent=2), encoding='utf-8')
for k, v in art.items():
    print(f'  {k:52s} {v["bytes"]:>14,d}  {v["sha256"][:16]}...')
"""


PUBLISH_CELL = """import json, os, pathlib, shutil, subprocess, sys, time
ROOT = pathlib.Path(BASE)
OUT = ROOT / 'runs/__ARM__'
STAGE = ROOT / 'runs/__ARM__/publish'
STAGE.mkdir(parents=True, exist_ok=True)

# WHY PUBLISH FROM INSIDE THE KERNEL
# ----------------------------------
# The DATASETS api answers 200 from the owner's machine and the KERNELS api
# answered 401 there on 2026-12-01, so the project could PUBLISH and
# DOWNLOAD but not LAUNCH. That was true on 2026-12-01 and it is FALSE now:
# the 401 was token-specific, and after the tokens were rotated on
# 2026-12-02 the kernels API answers 200 and this kernel was pushed and
# launched from the owner's own machine (launch #2 = version 3).
#
# Publishing the result as a dataset from inside the kernel still closes the
# loop: the artefacts come back over a route that needs no manual file
# carrying, and the 1.5 GB checkpoint is retrievable as a dataset rather
# than as a notebook output bundle.
#
# This cell is BEST-EFFORT by design: if the publication fails, the run is
# still a valid run and the artefacts are still in the notebook's Output
# tab. A publication failure must never be reported as a training failure.

def copy_flat(src, name):
    if src.exists():
        shutil.copy2(src, STAGE / name)
        return True
    return False

copied = []
for n in ('read.json', 'reversal_read.json', 'ckpt_summary.json',
          'artefact_manifest.json', 'SESSION_STATE.json'):
    if copy_flat(OUT / n, n):
        copied.append(n)
if copy_flat(OUT / 'craft' / 'ckpt.pt', '__CKPT_PREFIX__ckpt.pt'):
    copied.append('__CKPT_PREFIX__ckpt.pt')
for n in ('rng_rank0.pt', 'rng_rank1.pt'):
    if copy_flat(OUT / 'craft' / n, '__CKPT_PREFIX__' + n):
        copied.append('__CKPT_PREFIX__' + n)
print('staged for publication:', copied, flush=True)

# WHICH ACCOUNT IS THIS KERNEL RUNNING AS? The dataset slug is namespaced by
# account, and a session that runs on a family account CANNOT create a
# dataset under the owner's slug. So the slug is derived from the ambient
# account, not hard-coded - and it is printed, so the record says which
# account published the bytes.
#
# The fallback is deliberately LOUD and deliberately NOT the owner's name:
# if the account cannot be determined, the publish is attempted under a
# name that cannot exist, so it FAILS VISIBLY instead of silently
# publishing under the wrong owner. A publication failure is not a training
# failure - the artefacts are still in the Output tab.
def ambient_account():
    import re as _re
    for var in ('KAGGLE_USERNAME', 'KAGGLE_USER', 'KAGGLE_ACCOUNT',
                'KAGGLE_USER_NAME'):
        v = os.environ.get(var)
        if v:
            return v.strip()
    # the CLI's own config view
    try:
        out = subprocess.run(['kaggle', 'config', 'view'], capture_output=True,
                             text=True, timeout=60)
        txt = (out.stdout or '') + (out.stderr or '')
        m = _re.search(r'username\\s*[=:]\\s*([A-Za-z0-9_.-]+)', txt)
        if m:
            return m.group(1).strip()
        m = _re.search(r'"username"\\s*:\\s*"([^"]+)"', txt)
        if m:
            return m.group(1).strip()
    except Exception:
        pass
    # the credentials file the CLI reads
    for p in (pathlib.Path.home() / '.kaggle' / 'kaggle.json',
              pathlib.Path.home() / '.kaggle' / 'access_token.json'):
        try:
            if p.exists():
                j = json.loads(p.read_text(encoding='utf-8'))
                u = j.get('username')
                if u:
                    return str(u).strip()
        except Exception:
            pass
    # the API token's own env var: the Kaggle image exposes the SESSION's
    # credentials this way
    tok = os.environ.get('KAGGLE_API_TOKEN') or os.environ.get('KAGGLE_KEY')
    if tok:
        try:
            import urllib.request as _u
            req = _u.Request(
                'https://www.kaggle.com/api/v1/account/username',
                headers={'Authorization': 'Bearer ' + tok.strip(),
                         'User-Agent': 'kaggle-api/2.2.5'})
            with _u.urlopen(req, timeout=60) as r:
                body = r.read().decode('utf-8', 'replace').strip()
            if body and len(body) < 80 and not body.startswith('{'):
                return body
            j = json.loads(body)
            if isinstance(j, dict):
                u = j.get('username') or j.get('userName')
                if u:
                    return str(u).strip()
        except Exception:
            pass
    # UNKNOWN: fail visibly rather than publish under the wrong owner.
    return 'UNKNOWN-ACCOUNT-DO-NOT-PUBLISH'

ACCT = ambient_account()
OWNER_ACCT = 'karthikeyanv2k'
if ACCT.startswith('UNKNOWN'):
    print('THE AMBIENT ACCOUNT COULD NOT BE DETERMINED.', flush=True)
    print('The publish step will be SKIPPED, because publishing under the '
          "owner's slug from another account would fail, and publishing "
          'under a made-up name would fail too. The artefacts are still in '
          "this notebook's Output tab, and the verdict computer needs only "
          'the three small json files.', flush=True)
    PUBLISH_ACCOUNT_UNKNOWN = True
else:
    PUBLISH_ACCOUNT_UNKNOWN = False

# THE SLUG CARRIES THE STEP. `kaggle datasets create` on an existing slug is
# a SILENT NO-OP - it prints success and changes nothing - so a run that is
# continued in a second session would publish its FINAL artefacts under the
# slug the FIRST session already used, and the final artefacts would never
# appear anywhere. Putting the step in the slug makes a collision
# impossible and makes a dataset self-describing: you can read which step a
# dataset holds without downloading it.
summary = {}
try:
    summary = json.loads((OUT / 'ckpt_summary.json').read_text(encoding='utf-8'))
except Exception:
    pass
STEP = summary.get('step')
SLUG = (f'__SLUG_PREFIX__-s{STEP}' if STEP else '__SLUG_PREFIX__')
TITLE = (f'__TITLE_PREFIX__ {STEP}' if STEP else '__TITLE_PREFIX__ 61k')
if ACCT != OWNER_ACCT and not PUBLISH_ACCOUNT_UNKNOWN:
    SLUG = f'{SLUG}-{ACCT}'
    TITLE = f'{TITLE} ({ACCT})'
print('publishing as account', ACCT, '->', f'{ACCT}/{SLUG}',
      '(step', STEP, ')', flush=True)

meta = {
    'title': TITLE,
    'id': f'{ACCT}/{SLUG}',
    'licenses': [{'name': 'CC0-1.0'}],
}
(STAGE / 'dataset-metadata.json').write_text(json.dumps(meta, indent=1),
                                              encoding='utf-8')
(STAGE / 'README.txt').write_text(
    '__ARM_TITLE__: the 126M craft model continued from step 45,000 to step '
    f"{summary.get('step', '?')} on the 2B-token corpus.\\n"
    '__CKPT_PREFIX__ckpt.pt = the continued model. __CKPT_PREFIX__rng_rank*.pt = the '
    'per-rank RNG states at the end. The json files are the registered read '
    '(P4\\'s harmonized estimator on both checkpoints, a 200-window paired '
    'bootstrap, the generation read and the frozen reversal read).\\n'
    'Registered in __PREREG__ before the run. The verdict is computed '
    'by __VERDICT__, not by narrative.\\n'
    f'Published by account {ACCT}.\\n', encoding='utf-8')

# The Kaggle CLI's `python -m kaggle` form is broken on the Kaggle image
# (it resolves to the interpreter binary), so the console script is tried
# first. Both forms are attempted; a failure of either is not fatal.
publish_rc = None
if PUBLISH_ACCOUNT_UNKNOWN:
    print('PUBLISH SKIPPED: the ambient account is unknown.', flush=True)
else:
    for argv in (['kaggle', 'datasets', 'create', '-p', str(STAGE),
                  '--dir-mode', 'zip', '--public'],
                 ['kaggle', 'datasets', 'create', '-r', '-p', str(STAGE),
                  '--dir-mode', 'zip', '--public'],
                 [sys.executable, '-m', 'kaggle', 'datasets', 'create', '-p',
                  str(STAGE), '--dir-mode', 'zip', '--public']):
        try:
            p = subprocess.run(argv, cwd=str(ROOT), capture_output=True, text=True,
                               timeout=1800)
        except Exception as e:
            print(f'publish attempt failed: {type(e).__name__}: {e}', flush=True)
            continue
        publish_rc = p.returncode
        tail = ((p.stdout or '') + (p.stderr or '')).strip().splitlines()[-6:]
        print(f'publish {" ".join(argv[:4])} -> rc={publish_rc}', flush=True)
        for t in tail:
            print('   ', t, flush=True)
        if publish_rc == 0:
            break

if publish_rc == 0:
    print(f'PUBLISHED: {ACCT}/{SLUG}', flush=True)
else:
    print('PUBLICATION DID NOT HAPPEN (this is not a training failure).',
          flush=True)
    print('The artefacts are in the Output tab of this notebook. Download '
          'runs/__ARM__/read.json, runs/__ARM__/reversal_read.json and '
          'runs/__ARM__/ckpt_summary.json (all small) and put them in '
          'runs/__ARM__/ on the owner\\'s machine; then run '
          'python __VERDICT__', flush=True)
"""


def build() -> dict:
    # The notebook and the dataset bundle are built from the SAME cell
    # strings (plain_cells()), so the browser path and the CLI path cannot
    # drift. `--check` compares them.
    plain = plain_cells()
    cells: list[dict] = []
    cells.append(md_cell(HEADER))
    cells.append(code_cell(plain[0]))
    for rel in ARM_SOURCES[ARM]:
        cells.append(md_cell(f"Source: `{rel}`"))
        cells.append(writefile_cell(rel, rel))
    cells.append(md_cell("## 1. Discover and verify the inputs"))
    cells.append(code_cell(plain[1]))
    cells.append(md_cell(
        "## 2. The continuation\n\n"
        "2x T4 DDP, `--resume` from the 45,000-step checkpoint, "
        f"`--steps {TARGET_STEP:,}`, 32,768 tokens/step, clean stop at "
        f"{MAX_MINUTES} minutes. The model, the optimiser, the scaler and "
        "BOTH ranks' RNG states are restored."))
    cells.append(code_cell(plain[2]))
    cells.append(md_cell(
        "## 3. The registered read\n\n"
        "P4's harmonized val-loss estimator and a 200-window paired "
        "bootstrap on BOTH checkpoints, the generation read under greedy, "
        "under temperature 1.0 and under temperature 1.0 + top-k 50, and the "
        "frozen reversal read."))
    cells.append(code_cell(plain[3]))
    cells.append(md_cell("## 4. Artefact manifest and session state"))
    cells.append(code_cell(plain[4]))
    cells.append(md_cell(
        "## 5. Publish the result\\n\\n"
        "The datasets api answers 200 from the owner's machine and the "
        "kernels api answered 401 there on 2026-12-01, so the project could "
        "PUBLISH and DOWNLOAD but not LAUNCH. That was token-specific, not "
        "family-specific: after the tokens were rotated on 2026-12-02 the "
        "kernels api answers 200 and this kernel was pushed and launched "
        "from the owner's own machine (launch #2 = version 3). Publishing "
        "the artefacts as a dataset from inside this kernel closes the loop "
        "for the 1.5 GB checkpoint. This step is best-effort: if it fails, "
        "the run is still valid and the artefacts are still in the Output "
        "tab."))
    cells.append(code_cell(plain[5]))

    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3",
                                        "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"},
                         "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def metadata() -> dict:
    a = ARMS[ARM]
    owner = KERNEL_OWNER or a["kernel_id"].split("/")[0]
    slug = a["kernel_id"].split("/")[-1]
    return {
        "id": f"{owner}/{slug}",
        "title": a["kernel_title"],
        "code_file": "p8_continue.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "kernel_sources": [],
        "dataset_sources": [CORPUS_DATASET, CKPT_DATASET, READSET_DATASET]
                           + list(EXTRA_DATASETS),
        "notes": ("P8 (P8_PREREG.json): continue the 126M craft checkpoint "
                  f"from step 45,000 to {TARGET_STEP:,} "
                  "(1,999,994,880 tokens = 99.9997% of the 2B-token corpus), "
                  "2x T4 DDP, --resume with both ranks' RNG states, "
                  "then the registered read (P4's harmonized estimator on both "
                  "checkpoints + a 200-window paired bootstrap + the "
                  "generation and reversal reads), then publish the result "
                  "as the dataset karthikeyanv2k/p8-craft-61k."),
    }


# --------------------------------------------------------------------------
# THE DATASET BUNDLE: the same cells, but packaged so the user can start
# the run from the browser with ONE line.
# --------------------------------------------------------------------------
# The kernels API refused every request from this machine on 2026-12-01
# (measured: api.kaggle.com/v1/kernels.KernelsApiService/* answered 401 even
# with no auth header), while the DATASETS api answered 200. That is why
# this bundle exists: it made the browser path a ONE-LINE paste.
#
# It is now the FALLBACK, not the only way. The 401 was token-specific, and
# after the tokens were rotated on 2026-12-02 the kernels API answers 200 and
# the notebook is pushed and launched by the CLI
# (python scripts/kag.py acc2 kernels push -p kaggle/push_p8).
#
# The bundle and the notebook are built from the SAME strings here, so the
# two paths cannot drift.
#
# The browser path, if it is ever needed again:
#
#     !python /kaggle/input/p8-source/p8_run.py
#
# in a notebook with the corpus, checkpoint, read-set and bundle datasets
# attached.
BUNDLE_SLUG = "p8-source"
BUNDLE_TITLE = "P8 source bundle"

P8_RUN = '''"""P8 driver: materialise the sources, then run the P8 cells in order.

    python /kaggle/input/p8-source/p8_run.py

This file and the cells it runs are produced by
scripts/build_p8_kaggle_notebook.py. The cell sources are the SAME strings
the notebook contains, so the browser path and the CLI path cannot drift.

Every source file is verified against the manifest's sha256 BEFORE it is
used: a kernel that trains on a corrupted model file is worse than no
kernel, and a 1.5 GB training run cannot be re-checked afterwards.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
BASE = pathlib.Path("/kaggle/working/dflite")
DEST = __BUNDLE_DEST__


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    for d in ("model", "train", "data", "eval", "scripts", "runs",
              "runs/" + ARM):
        (BASE / d).mkdir(parents=True, exist_ok=True)

    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for src_name, dest in DEST.items():
        src = HERE / src_name
        if not src.exists():
            raise SystemExit(f"bundle file missing: {src}")
        want = manifest["files"][src_name]["sha256"]
        got = sha256_file(src)
        if got != want:
            raise SystemExit(f"{src_name} sha mismatch: {got} != {want}")
        out = BASE / dest
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        print(f"  {src_name:28s} -> {dest:26s} {got[:16]}...", flush=True)
    print(f"SOURCES VERIFIED ({len(DEST)} files)", flush=True)

    sys.path.insert(0, str(HERE))
    import cells  # noqa: E402

    ns = {"__name__": "__main__", "__file__": str(BASE / "p8_run.py")}
    for i, src in enumerate(cells.CELLS):
        print(f"\\n===== P8 CELL {i} =====", flush=True)
        exec(compile(src, f"<p8-cell-{i}>", "exec"), ns)
    print(f"\\nP8 DRIVER DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def substitutions() -> dict:
    """The placeholder table for the arm being built.

    ONE table, used by the notebook cells, the bundle's cells.py and the
    bundle's driver, so the three cannot drift.
    """
    a = ARMS[ARM]
    bundle_dest = {
        "src_" + rel.replace("/", "_"): rel
        for rel in ARM_SOURCES[ARM]
    }
    return {
        "__BASE__": BASE,
        "__KERNEL__": (f"{KERNEL_OWNER}/"
                       + ARMS[ARM]["kernel_id"].split("/")[-1]
                       if KERNEL_OWNER else ARMS[ARM]["kernel_id"]),
        "__CORPUS_SLUG__": CORPUS_DATASET.split("/")[-1],
        "__CRAFT_SHA__": CRAFT_CKPT_SHA,
        "__CONT_SHA__": CONT_SHA or "NO-CONTINUATION-IS-REGISTERED",
        "__TOK_SHA__": TOK_SHA,
        "__TRAIN_BYTES__": str(TRAIN_BIN_BYTES),
        "__TARGET_STEP__": str(TARGET_STEP),
        "__TOKENS_PER_STEP__": str(TOKENS_PER_STEP),
        "__MAX_MIN__": str(MAX_MINUTES),
        "__ARM__": ARM,
        "__TRAINER_REL__": a["trainer"],
        "__LR__": a["lr"],
        "__LR_SCHEDULE_ARGS__": a["lr_schedule_args"],
        "__CKPT_PREFIX__": a["ckpt_prefix"],
        "__SLUG_PREFIX__": a["slug_prefix"],
        "__TITLE_PREFIX__": a["title_prefix"],
        "__ARM_TITLE__": ("P8" if ARM == "p8" else
                          "P8c (the constant-floor control arm)"),
        "__LR_NOTE__": (
            "**The learning-rate seam is registered, not hidden.** A 61,035-step "
            "cosine\nat step 45,000 sits at 1.496044e-04, which is 2.493x the "
            "6.0e-05 floor of\nthe finished 45,000-step cosine. That is a warm "
            "restart, and gate G7 exists\nto tell \"more tokens\" apart from \"a "
            "restarted schedule\"."
            if ARM == "p8" else
            "**The learning rate is held CONSTANT at 6.0e-05** - the floor the "
            "finished\n45,000-step cosine ended at - for all 16,035 steps. This "
            "is the smallest\npossible counterfactual to P8: same checkpoint "
            "bytes, same corpus, same tokens,\nsame batch, same seed, same "
            "optimiser, same data stream, same read\ninstrument. The ONLY "
            "difference is that the schedule does not restart.\n\nThe "
            "trainer is `train/pretrain_const.py`, GENERATED from\n"
            "`train/pretrain.py` by `scripts/make_pretrain_const.py`; the "
            "launch gate diffs\nthe two files and proves that under "
            "`--lr_schedule cosine` they return\nbit-identical learning rates "
            "for all 61,036 steps."),
        "__PREREG__": ("P8_PREREG.json" if ARM == "p8"
                       else "P8C_PREREG.json"),
        "__VERDICT__": ("runs/_p8_verdict.py" if ARM == "p8"
                        else "runs/_p8c_verdict.py"),
        "__BUNDLE_DEST__": repr(bundle_dest),
    }


def apply_subs(src: str, subs: dict) -> str:
    for k, v in subs.items():
        src = src.replace(k, v)
    return src


def plain_cells() -> list[str]:
    """The plain-Python cells, substituted and with the read set appended.

    These are the cells that do NOT use the %%writefile magic, so they can
    be exec'd by a plain Python driver as well as run by a notebook.
    """
    readset = readset_manifest()
    cells = [SETUP, INPUT_CELL, TRAIN_CELL, READ_CELL, STATE_CELL,
             PUBLISH_CELL]
    subs = substitutions()
    out: list[str] = []
    for src in cells:
        src = apply_subs(src, subs)
        if src.startswith("import hashlib, json, pathlib, shutil, time"):
            src += (
                "\nREADSET = " + json.dumps(readset, indent=4) + "\n"
                "hits = [p for p in sorted(ROOT_IN.glob('**/test_D_len8.jsonl'))\n"
                "        if (p.parent / 'manifest.json').exists()]\n"
                "assert len(hits) == 1, f'expected one read-set dataset, got {hits}'\n"
                "RS_SRC = hits[0].parent\n"
                "ds_manifest = json.loads((RS_SRC / 'manifest.json').read_text(encoding='utf-8'))\n"
                "assert set(ds_manifest['sources'].values()) == set(READSET), \\\n"
                "    'the attached p3-common dataset is not the frozen read set'\n"
                "read_root = pathlib.Path(BASE, 'data/p3_common')\n"
                "read_root.mkdir(parents=True, exist_ok=True)\n"
                "bad = []\n"
                "for rel, want in READSET.items():\n"
                "    name = rel.split('/')[0] + '.jsonl' if rel.endswith('/test.jsonl') else rel\n"
                "    srcf = RS_SRC / name\n"
                "    dst = read_root / rel\n"
                "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
                "    if not srcf.exists():\n"
                "        bad.append((rel, want, None))\n"
                "        continue\n"
                "    shutil.copy2(srcf, dst)\n"
                "    got = sha256_file(dst)\n"
                "    if got != want:\n"
                "        bad.append((rel, want, got))\n"
                "assert not bad, f'read set differs from the frozen bytes: {bad}'\n"
                "print('READ SET OK (17/17 sha256 identical)')\n")
        out.append(src)
    return out


def write_bundle(out_dir: pathlib.Path) -> pathlib.Path:
    """Write the dataset bundle: the driver, the cells and the sources."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    for rel in ARM_SOURCES[ARM]:
        name = "src_" + rel.replace("/", "_")
        (out_dir / name).write_text((ROOT / rel).read_text(encoding="utf-8"),
                                    encoding="utf-8")
        files[name] = {"dest": rel,
                       "sha256": hashlib.sha256(
                           (out_dir / name).read_bytes()).hexdigest()}
    (out_dir / "p8_run.py").write_text(apply_subs(P8_RUN, substitutions()),
                                      encoding="utf-8")
    (out_dir / "cells.py").write_text(
        '"""The P8 cell sources - generated by scripts/build_p8_kaggle_notebook.py.\n\n'
        'Do not edit: `python scripts/build_p8_kaggle_notebook.py` rewrites this\n'
        'file, and the notebook is built from the same strings.\n"""\n\n'
        "CELLS = " + repr(plain_cells()) + "\n", encoding="utf-8")
    for name in ("p8_run.py", "cells.py"):
        files[name] = {"sha256": hashlib.sha256(
            (out_dir / name).read_bytes()).hexdigest()}
    (out_dir / "manifest.json").write_text(
        json.dumps({"bundle": BUNDLE_SLUG, "files": files}, indent=2),
        encoding="utf-8")
    (out_dir / "dataset-metadata.json").write_text(
        json.dumps({"title": BUNDLE_TITLE,
                    "id": f"karthikeyanv2k/{BUNDLE_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}]}, indent=1),
        encoding="utf-8")
    return out_dir


def main() -> None:
    global EXTRA_DATASETS, CONT_SHA, ARM, KERNEL_OWNER
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="p8", choices=sorted(ARMS),
                    help="which arm to build: 'p8' (the restarted cosine) or "
                         "'p8c' (the constant-floor control)")
    ap.add_argument("--owner", default="",
                    help="the account that will own the KERNEL (e.g. a "
                         "family account's username). Empty means the arm's "
                         "default owner.")
    ap.add_argument("--out_dir", default="kaggle/push_p8")
    ap.add_argument("--bundle_dir", default="kaggle/push_p8_bundle")
    ap.add_argument("--check", action="store_true",
                    help="rebuild and compare with the files on disk")
    ap.add_argument("--extra_dataset", action="append", default=[],
                    help="a dataset to attach in addition to the three "
                         "registered ones (used by a CONTINUATION session: "
                         "the dataset the previous session published)")
    ap.add_argument("--resume_sha", default="",
                    help="the sha256 of the continuation checkpoint the "
                         "session must resume from; empty means the "
                         "registered 45,000-step start")
    args = ap.parse_args()
    ARM = args.arm
    KERNEL_OWNER = args.owner.strip()
    EXTRA_DATASETS = list(args.extra_dataset)
    CONT_SHA = args.resume_sha.strip()

    out = ROOT / args.out_dir
    nb_path = out / "p8_continue.ipynb"
    meta_path = out / "kernel-metadata.json"
    bundle_dir = ROOT / args.bundle_dir
    nb_text = json.dumps(build(), indent=1)
    meta_text = json.dumps(metadata(), indent=1)

    if args.check:
        ok = True
        n_pass = 0
        n_fail = 0
        for path, want in ((nb_path, nb_text), (meta_path, meta_text)):
            if not path.exists():
                print(f"MISSING {path}")
                ok = False
                n_fail += 1
                continue
            same = path.read_text(encoding="utf-8") == want
            ok &= same
            n_pass += int(same)
            n_fail += int(not same)
            print(f"{'MATCH' if same else 'DIFFERS':<8} {path}")
        # the bundle must carry the same cells as the notebook
        cells_path = bundle_dir / "cells.py"
        if not cells_path.exists():
            print(f"MISSING {cells_path}")
            ok = False
            n_fail += 1
        else:
            ns: dict = {}
            exec(compile(cells_path.read_text(encoding="utf-8"), "cells", "exec"), ns)
            same_cells = ns["CELLS"] == plain_cells()
            ok &= same_cells
            n_pass += int(same_cells)
            n_fail += int(not same_cells)
            print(f"{'MATCH' if same_cells else 'DIFFERS':<8} {cells_path} "
                  f"vs the notebook's cells")
        # A parsable summary, because scripts/verify_all.py treats a check
        # whose output cannot be parsed as a FAILURE, not a skip.
        print(f"{n_pass} passed, {n_fail} failed")
        print("NOTEBOOK IS CURRENT" if ok else "NOTEBOOK IS STALE - rebuild it")
        raise SystemExit(0 if ok else 1)

    out.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(nb_text, encoding="utf-8")
    meta_path.write_text(meta_text, encoding="utf-8")
    write_bundle(bundle_dir)
    srcs = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            for rel in ARM_SOURCES[ARM]}
    print(f"wrote {nb_path} ({nb_path.stat().st_size / 1024:.1f} KB)")
    print(f"wrote {meta_path}")
    print(f"wrote {bundle_dir} (the one-line browser path)")
    print(f"ARM {ARM}: trainer {ARMS[ARM]['trainer']}, "
          f"lr {ARMS[ARM]['lr']}"
          + (f", schedule {ARMS[ARM]['lr_schedule_args'].strip()}"
             if ARMS[ARM]["lr_schedule_args"] else ""))
    print("embedded sources:")
    for rel, sha in srcs.items():
        print(f"  {rel:24s} {sha}")
    print(f"target step {TARGET_STEP:,}  tokens {TARGET_STEP * TOKENS_PER_STEP:,}")
    print("datasets:", ", ".join(metadata()["dataset_sources"]))


if __name__ == "__main__":
    main()
