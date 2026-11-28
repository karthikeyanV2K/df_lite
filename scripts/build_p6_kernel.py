"""Build the P6 Kaggle notebook from the repository sources.

The notebook is generated, not hand-maintained, so the source that runs on
Kaggle is byte-identical to the source in the repo (and the hashes in
P6_PREREG.json describe exactly what runs).

What the session does:
  1. write the source files into /kaggle/working/dflite
  2. verify the corpus and the craft checkpoint from the MOUNT (sha256)
  3. run the trainer's selftest (the registered implementation gate G0)
  4. train the four arms in the registered priority order (A0, A1, A2, A3),
     each 2,000 steps of 32,768 tokens on 2x T4
  5. run the REGISTERED read on every checkpoint: the generation read
     (scripts/p6_eval.py, greedy, 200 tokens) and the circuit read
     (eval/p5_induction.py, byte-identical), plus the copy-pressure probe
  6. write the artefact manifest and the session state

Usage:
    python scripts/build_p6_kernel.py --out kaggle/push_p6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (source file in the repo, destination inside the notebook's dflite tree)
# THE EMBEDDED SET MUST BE IMPORT-CLOSED.
#
# The notebook is not a package - it is a tree of files written with
# %%writefile. A module that is NOT written here cannot be imported, even if
# the module that needs it is. The previous 8-file set was NOT closed:
#
#   eval/fast_sample.py   -> from cpt_bpe import BpeCodec
#   scripts/p6_eval.py    -> from cpt_bpe import BpeCodec
#   train/cpt_bpe.py      -> from ckpt_utils import save_checkpoint
#                            from batchgen import generate_greedy
#
# so the generation read - the source of G1's PRIMARY metric - would have
# died on Kaggle with ModuleNotFoundError, AFTER the arms had burned their
# GPU hours. `scripts/p6_push_check.py` now computes this closure with an
# AST scan and refuses to pass a notebook that is not closed.
SOURCE_FILES = [
    ("model/gpt.py", "model/gpt.py"),
    ("train/pretrain.py", "train/pretrain.py"),
    ("train/ckpt_utils.py", "train/ckpt_utils.py"),
    ("train/cpt_bpe.py", "train/cpt_bpe.py"),
    ("train/pretrain_ul.py", "train/pretrain_ul.py"),
    ("eval/batchgen.py", "eval/batchgen.py"),
    ("eval/fast_sample.py", "eval/fast_sample.py"),
    ("eval/p5_induction.py", "eval/p5_induction.py"),
    ("scripts/p6_eval.py", "scripts/p6_eval.py"),
    ("scripts/copy_pressure.py", "scripts/copy_pressure.py"),
    ("scripts/repeat_prevalence.py", "scripts/repeat_prevalence.py"),
]

# The arms, in the registered priority order. lambda and k come from
# P6_PREREG.json (design.arms, amendment A4); the rest is the registered
# schedule.
ARMS = [
    ("A0", 0.0, 8),
    ("A1", 16.0, 8),
    ("A2", 64.0, 8),
    ("A3", 64.0, 16),
]
FT_STEPS = 2000
FT_LR = "6e-5"
FT_WARMUP = 50
BATCH = 8
ACCUM = 2
SEED = 424243
MAX_MINUTES_PER_ARM = 95
SESSION_BUDGET_MIN = 330

HEADER = """# P6 - the training-side anti-repetition penalty (four arms)

Registered in `P6_PREREG.json` **before** this kernel ran (with amendment A1,
also before any arm existed).

The question: the 126M craft model and the 44M base both collapse into one
repeated sentence under greedy decoding, and P5 showed WHY - a two-head
induction circuit that copies a repeated context, verified causal by ablation.
Can a training-side penalty break that loop, and what does it cost the copy
capability?

The four arms all start from the SAME checkpoint (the craft model at step
45,000), see the SAME data windows in the SAME order, and run the SAME
schedule. The ONLY difference is the penalty term:

| arm | lambda | k | role |
|---|---|---|---|
| A0 | 0 | 8 | control - the identical code path with the penalty off |
| A1 | 16 | 8 | primary treatment |
| A2 | 64 | 8 | exploratory high dose (the dose at which the local flip simulation says the argmax can change at a majority of the loop's copy positions) |
| A3 | 64 | 16 | exploratory surgical rung (same pressure, fires on 0.37% of natural positions instead of 1.59%) |

The session trains the arms in that order (A0 + A1 are the confirmatory pair
and are enough for a verdict), then runs the registered read on every
checkpoint: the generation read (greedy, 200 new tokens, 20 fixed prompts) and
the circuit read (`eval/p5_induction.py`, byte-identical to P5's).

**Inputs:** `karthikeyanv2k/p6-lm44m-pretrain-data` (the corpus) and
`karthikeyanv2k/p4-craft-ckpts` (the craft checkpoint, sha-verified in-kernel
before it is used).

(The corpus slug is NOT `lm44m-pretrain-data` - that slug belongs to the
Phase-2 corpus-building NOTEBOOK, and Kaggle refuses to create a dataset with
a slug a notebook already owns. It reports that as a TITLE collision, which
is why it is so confusing. The corpus now lives in a dataset of its own,
with the registered bytes: train.bin 4,000,000,000 B sha256 a57430fc... and
val.bin 10,000,000 B sha256 85f414dd..., exactly the hashes
data/p3_input_hashes.json pins for the output the craft checkpoint was
trained on.)
"""

SETUP = """import os, pathlib, time, torch
BASE = '/kaggle/working/dflite'
for d in ('model', 'train', 'eval', 'scripts', 'runs', 'runs/p6'):
    pathlib.Path(BASE, d).mkdir(parents=True, exist_ok=True)
STARTED_AT = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
print('P6 KERNEL START at', STARTED_AT, flush=True)
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      'devices', torch.cuda.device_count(), flush=True)
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  gpu {i}: {props.name}  {props.total_memory / 1e9:.1f} GB')
assert torch.cuda.is_available(), 'no GPU: this kernel needs CUDA'
assert torch.cuda.device_count() == 2, (
    f'expected 2 T4s, found {torch.cuda.device_count()}; '
    'push with machine_shape=NvidiaTeslaT4')
print('CUDA_VISIBLE_DEVICES=', os.environ.get('CUDA_VISIBLE_DEVICES'))
"""

VERIFY = """## 1. Discover, verify and mount the inputs

Nothing is trained until the corpus and the craft checkpoint are found and
sha-verified. The craft checkpoint's sha256 must be the registered one
(e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729).
"""
VERIFY_CODE = """import hashlib, json, pathlib
root = pathlib.Path('/kaggle/input')
print('mount root:', root)

def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()

# THE FULL MOUNT TREE IS PRINTED, so that a failure to find the inputs is
# diagnosable from the log alone - without guessing.
#
# The first P6 push died in 21 seconds on 'assert tok_hits', and the log said
# only 'mounts: /kaggle/input/datasets'. That was not enough to tell WHY.
# Kaggle mounts datasets under /kaggle/input/datasets/<owner>/<slug>/, which
# is a DIFFERENT tree shape from the old /kaggle/input/<slug>/.
print('mount tree (files):')
_mt = []
for p in sorted(root.rglob('*')):
    try:
        if p.is_file():
            _mt.append((p, p.stat().st_size))
    except OSError:
        pass
for p, sz in _mt[:200]:
    print(f'   {p}  {sz:,} B')
if len(_mt) > 200:
    print(f'   ... and {len(_mt)-200} more files')
print(f'  total files under {root}: {len(_mt)}')

# THE CORPUS LAYOUT HAS THREE KNOWN FORMS, AND THE KERNEL MUST ACCEPT ALL
# THREE. The first two pushes died on this, for two different reasons.
#
#   (a) <dataset>/pretrain_data/{tokenizer.json, train.bin, val.bin}
#       - the layout of the Phase-2 KERNEL output, which the Phase-3 and
#         Phase-4 kernels mounted
#   (b) <dataset>/{tokenizer.json, train.bin, val.bin}
#       - the layout of the DATASET `karthikeyanv2k/p6-lm44m-pretrain-data`,
#         because `kaggle datasets create --dir-mode zip` FLATTENS the
#         staging directory. MEASURED on the real upload: the dataset lists
#         'meta.json', 'tokenizer.json', 'train.bin', 'val.bin' at its ROOT
#         and has NO 'pretrain_data/' folder.
#   (c) <mount-root>/datasets/<owner>/<slug>/{...}
#       - the MOUNT ROOT Kaggle uses today, measured from the first push's
#         log: 'mounts: /kaggle/input/datasets'.
#
# Forms (b) and (c) compose: the flattened corpus under the new mount root.
# The glob is recursive, so the mount root is handled by `**`; what has to be
# fixed is the LAYOUT INSIDE the dataset, which is what (a) and (b) are.
#
# THE FALLBACK IN THE FIRST PUSH WAS A TAUTOLOGY:
#
#     and (p.parent / 'pretrain_data').name != 'pretrain_data'
#
# `(p.parent / 'pretrain_data')` is a PATH CONSTRUCTION; its `.name` is the
# last component of that path, which is ALWAYS the string 'pretrain_data',
# whether or not anything exists there. The clause was therefore False for
# every possible parent, and the fallback glob could never return anything.
# PROVED in runs/_validate_mount_discovery.py.
CORPUS_SLUG = 'p6-lm44m-pretrain-data'

def _has_train_bin(p):
    return (p.parent / 'train.bin').exists()

def find_corpus(root):
    \"\"\"(tokenizer_path, layout_name, candidates) - the corpus, or Nones.\"\"\"
    cands = [p for p in sorted(root.glob('**/tokenizer.json'))
             if _has_train_bin(p)]
    # prefer a candidate that lives inside the corpus dataset itself
    pref = [p for p in cands if CORPUS_SLUG in p.parts]
    if pref:
        cands = pref
    if not cands:
        return None, None, []
    # the registered layout wins when both are present
    reg = [p for p in cands if p.parent.name == 'pretrain_data']
    if reg:
        return reg[0], 'pretrain_data/', cands
    return cands[0], 'root/', cands

TOK, CORPUS_LAYOUT, _cands = find_corpus(root)
# THE CRAFT CHECKPOINT'S REAL NAME ON KAGGLE IS `craft_ckpt.pt`. The old glob
# looked for `lm126m_craft/ckpt.pt`, which matches NOTHING in that dataset, so
# the kernel would have died on `assert ck_hits` before training a single
# step. Both spellings are accepted; the live one is listed first.
ck_hits = (sorted(root.glob('**/craft_ckpt.pt'))
           or sorted(root.glob('**/lm126m_craft/ckpt.pt')))
assert TOK, ('corpus not mounted - no directory with a tokenizer.json AND a '
             'sibling train.bin was found under ' + str(root) + '. '
             'Mount tree printed above; candidates: ' + repr(_cands))
assert ck_hits, ('craft checkpoint not mounted - expected craft_ckpt.pt. '
                 'Mount tree printed above')
CORPUS = TOK.parent
CRAFT_CKPT = ck_hits[0]

# the corpus file SIZE is asserted too, because a truncated mount would
# train on half the data and still pass a sha check on the tokenizer
TRAIN_BIN = CORPUS / 'train.bin'
REG_TRAIN_BYTES = 4_000_000_000
assert TRAIN_BIN.stat().st_size == REG_TRAIN_BYTES, (
    f'train.bin is {TRAIN_BIN.stat().st_size:,} B, expected '
    f'{REG_TRAIN_BYTES:,} B - the corpus is truncated or wrong')

TOK_SHA = sha256_file(TOK)
CRAFT_SHA = sha256_file(CRAFT_CKPT)
REG_TOK_SHA = '26b1f9c67e08378096c166ea'
REG_CRAFT_SHA = 'e6d9fd6077297de572ba0982356838a782082dd115d12cb7d4730e38accd6729'
print('corpus     ', CORPUS, '(layout', CORPUS_LAYOUT + ')')
print('tokenizer  ', TOK_SHA)
print('train.bin  ', f'{TRAIN_BIN.stat().st_size:,} B')
print('craft ckpt ', CRAFT_CKPT, CRAFT_SHA)
assert CRAFT_SHA == REG_CRAFT_SHA, (
    f'craft checkpoint sha mismatch: {CRAFT_SHA} != {REG_CRAFT_SHA}')
assert TOK_SHA.startswith(REG_TOK_SHA), f'tokenizer sha mismatch: {TOK_SHA}'
print('INPUTS VERIFIED')
"""

SELFTEST = """## 2. The implementation gate (G0)

`train/pretrain_ul.py --selftest` proves that the trainer's re-implemented
forward is numerically identical to `GPT.forward` (the model file is NOT
modified) and that the copy-position mask is exactly the registered rule.
This must pass BEFORE any arm is trained.
"""
SELFTEST_CODE = """import subprocess, sys, pathlib
ROOT = pathlib.Path(BASE)
p = subprocess.run([sys.executable, 'train/pretrain_ul.py', '--selftest',
                    '--data', 'x', '--ckpt', 'x', '--out', 'x'],
                   cwd=ROOT, capture_output=True, text=True)
print(p.stdout)
print(p.stderr[-2000:] if p.returncode else '')
assert p.returncode == 0, 'trainer selftest FAILED'
print('SELFTEST PASS')
"""

TRAIN = """## 3. Train the arms (registered order: A0, A1, A2, A3)

Two processes with explicit RANK/WORLD_SIZE env vars, not torchrun: on this
Kaggle image torchrun's child command resolved to the interpreter binary
itself and died with an ELF/SyntaxError before any training (P4's finding).
Each process sees exactly one GPU via CUDA_VISIBLE_DEVICES.

Each arm: 2,000 optimizer steps x 32,768 tokens = 65,536,000 tokens, LR 6e-5
with a 50-step warmup and a cosine to a 0.1x floor over the fine-tune's own
horizon, batch 8 x accum 2 per GPU. The session stops cleanly between arms if
it runs out of its wall-clock budget; the confirmatory pair A0+A1 is trained
first so a verdict is always possible.
"""
TRAIN_CODE = """import json, os, pathlib, shutil, socket, subprocess, sys, threading, time
ROOT = pathlib.Path(BASE)
RUNS = ROOT / 'runs/p6'
RUNS.mkdir(parents=True, exist_ok=True)
FILTER = ('step ', 'EVAL', 'initial', 'DONE', 'Error', 'Traceback', 'rank=')

def run_ddp(args, tag, script='train/pretrain_ul.py'):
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
        f = open(RUNS / f'{tag}_rank{r}.log', 'w', encoding='utf-8')
        p = subprocess.Popen([sys.executable, '-u', script] + args,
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

ARMS = __ARMS__
FT_STEPS = __FT_STEPS__
FT_LR = '__FT_LR__'
FT_WARMUP = __FT_WARMUP__
BATCH, ACCUM = __BATCH__, __ACCUM__
SEED = __SEED__
MAX_MINUTES_PER_ARM = __MAX_MINUTES__
SESSION_BUDGET_MIN = __BUDGET__

t_start = time.time()
arm_status = {}
for name, lam, k in ARMS:
    elapsed_min = (time.time() - t_start) / 60.0
    if elapsed_min > SESSION_BUDGET_MIN:
        print(f'SESSION BUDGET reached ({elapsed_min:.0f} min): skipping {name}')
        arm_status[name] = {'trained': False, 'reason': 'session budget'}
        continue
    run_dir = RUNS / name
    if (run_dir / 'result.json').exists():
        print(f'{name}: result.json already exists, skipping')
        arm_status[name] = {'trained': True, 'reason': 'already present'}
        continue
    args = ['--data', str(CORPUS), '--ckpt', str(CRAFT_CKPT),
            '--out', str(run_dir),
            '--ft_steps', str(FT_STEPS), '--ft_lr', FT_LR,
            '--ft_warmup', str(FT_WARMUP),
            '--ul_lambda', str(lam), '--ul_k', str(k),
            '--batch_size', str(BATCH), '--accum', str(ACCUM),
            '--eval_every', '500', '--eval_batches', '20',
            '--log_every', '25', '--save_every', '500',
            '--seed', str(SEED), '--device', 'cuda',
            '--tokenizer', str(TOK),
            '--max_minutes', str(MAX_MINUTES_PER_ARM)]
    print('+' + name + ':', ' '.join(args), flush=True)
    t0 = time.time()
    rcs = run_ddp(args, name)
    wall = (time.time() - t0) / 60.0
    print(f'{name}: ranks rc={rcs} wall={wall:.1f} min', flush=True)
    if rcs != [0, 0]:
        for r in (0, 1):
            log = RUNS / f'{name}_rank{r}.log'
            if log.exists():
                txt = log.read_text(encoding='utf-8', errors='replace')
                print(f'--- {log.name} tail ---')
                print(chr(10).join(txt.splitlines()[-25:]), flush=True)
        raise SystemExit(f'{name} failed: {rcs}')
    res = json.loads((run_dir / 'result.json').read_text(encoding='utf-8'))
    arm_status[name] = {'trained': True, 'wall_min': wall,
                        'ul_lambda': lam, 'ul_k': k, **res}
    print(name, 'RESULT', json.dumps(arm_status[name]), flush=True)

print('ARMS DONE', json.dumps(arm_status, indent=2), flush=True)
(RUNS / 'arm_status.json').write_text(json.dumps(arm_status, indent=2),
                                      encoding='utf-8')
"""

READ = """## 4. The registered read

One read, after the arms. It produces, for every checkpoint (the craft
baseline and each trained arm):

  * `p6_eval.py`  - the generation read: 20 registered prompts, greedy,
    200 new tokens, with the paired bootstrap and the exact McNemar test
    against the control arm A0;
  * `p5_induction.py` - the circuit read, byte-identical to P5's, which also
    returns the harmonized English val loss;
  * `copy_pressure.py` - the mechanism probe (gate G5): the model's probability
    of the copied token at k=8 copy positions.

The craft baseline is re-measured HERE, on this device, with these scripts, so
the estimator is identical by construction rather than copied from a log.

Devices: the generation read and the mechanism probe run on the GPU (fp32,
no autocast); the circuit read is CPU-bound by construction and runs on the
CPU - `eval/p5_induction.py` is byte-identical to P5's and has no device
switch. Every checkpoint inside a comparison is read on the same device in the
same session, so each comparison is internally consistent.

The five circuit reads run in PARALLEL: done one after another they would
consume ~75 minutes of the session's wall-clock quota (Kaggle bills the
session, not the GPU), and in parallel they take ~20.
"""
READ_CODE = """import json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(BASE)
RUNS = ROOT / 'runs/p6'
CK = {'craft': pathlib.Path(CRAFT_CKPT)}
for name in ('A0', 'A1', 'A2', 'A3'):
    p = RUNS / name / 'ckpt.pt'
    if p.exists():
        CK[name] = p
print('checkpoints for the read:', {k: str(v) for k, v in CK.items()}, flush=True)

def run(cmd, log):
    t0 = time.time()
    print('+', ' '.join(str(c) for c in cmd), flush=True)
    with open(log, 'w', encoding='utf-8') as f:
        p = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=f,
                           stderr=subprocess.STDOUT, text=True)
    tail = pathlib.Path(log).read_text(encoding='utf-8', errors='replace')
    print(chr(10).join(tail.splitlines()[-14:]), flush=True)
    print(f'  rc={p.returncode} wall={(time.time()-t0)/60:.1f} min', flush=True)
    return p.returncode

# 4a. the generation read. A0 is the CONTROL for the paired statistics; the
#     craft baseline is a REFERENCE. --control makes that explicit.
#     It runs on the GPU (fp32, no autocast): every checkpoint in the
#     comparison is read on the same device in the same session, so the
#     comparison is internally consistent.
ckpt_args = [f'{k}={v}' for k, v in CK.items()]
rc = run([sys.executable, 'scripts/p6_eval.py', '--ckpts', *ckpt_args,
          '--control', 'A0' if 'A0' in CK else list(CK)[0],
          '--tokenizer', str(TOK), '--max_new', '200', '--threads', '4',
          '--device', 'cuda', '--out', 'runs/p6/generation.json'],
         RUNS / 'generation_read.log')
print('generation read rc', rc, flush=True)

# 4b. the circuit read (byte-identical to P5's) + the harmonized val loss.
#     It is CPU-bound by construction, so the checkpoints are read in
#     PARALLEL: five sequential CPU reads would burn ~75 minutes of the
#     session's wall-clock quota (Kaggle bills the session, not the GPU),
#     while in parallel they take ~20.
p5_procs = []
for name, path in CK.items():
    cmd = [sys.executable, 'eval/p5_induction.py', '--ckpt', str(path),
           '--label', name, '--out', f'runs/p6/p5_{name}.json',
           '--val_bin', str(CORPUS / 'val.bin'),
           '--n_seq', '128', '--L', '64', '--batch', '16',
           '--seed', '50505', '--eval_seed', '12345',
           '--val_batches', '20', '--topk', '3']
    log = open(RUNS / f'p5_{name}.log', 'w', encoding='utf-8')
    print('+ [parallel]', ' '.join(str(c) for c in cmd), flush=True)
    p5_procs.append((name, subprocess.Popen(
        [str(c) for c in cmd], cwd=ROOT, stdout=log,
        stderr=subprocess.STDOUT, text=True), log))
for name, proc, log in p5_procs:
    rc = proc.wait()
    log.close()
    tail = (RUNS / f'p5_{name}.log').read_text(encoding='utf-8', errors='replace')
    print(f'--- p5 {name} rc={rc} ---', flush=True)
    print(chr(10).join(tail.splitlines()[-10:]), flush=True)

# 4c. the mechanism probe (G5) - on the GPU, seconds per checkpoint.
#     The seed is passed EXPLICITLY, not left to the script's default.
for name, path in CK.items():
    rc = run([sys.executable, 'scripts/copy_pressure.py', '--ckpt', str(path),
              '--label', name, '--val_bin', str(CORPUS / 'val.bin'),
              '--windows', '6', '--ks', '4', '8', '16', '--device', 'cuda',
              '--seed', '20261120',
              '--out', f'runs/p6/copy_pressure_{name}.json'],
             RUNS / f'copy_pressure_{name}.log')
    print(f'copy pressure {name} rc', rc, flush=True)

# 4d. the repeat prevalence inside the notebook (the G0 rate check)
rc = run([sys.executable, 'scripts/repeat_prevalence.py',
          '--train_bin', str(CORPUS / 'train.bin'),
          '--val_bin', str(CORPUS / 'val.bin'),
          '--windows', '48', '--out', 'runs/p6/repeat_prevalence.json'],
         RUNS / 'repeat_prevalence.log')
print('prevalence rc', rc, flush=True)
print('READ PHASE DONE', flush=True)
"""

MANIFEST = """## 5. Artefact manifest and session state
"""
MANIFEST_CODE = """import json, pathlib, time
ROOT = pathlib.Path(BASE)
art = {}
for p in sorted((ROOT / 'runs').rglob('*')):
    if p.is_file() and p.suffix in ('.pt', '.json', '.jsonl', '.log'):
        art[str(p.relative_to(ROOT))] = {
            'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
(ROOT / 'runs/p6/artefact_manifest.json').write_text(
    json.dumps({'files': art}, indent=2), encoding='utf-8')
for k, v in art.items():
    print(f'  {k:52s} {v["bytes"]:>14,d}  {v["sha256"][:16]}...')

state = {
    'kernel': 'karthikeyanv2k/p6-anti-repetition-penalty',
    'started_at': STARTED_AT,
    'finished_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'craft_ckpt_sha256': CRAFT_SHA,
    'tokenizer_sha256': TOK_SHA,
    'arms': json.loads((ROOT / 'runs/p6/arm_status.json').read_text(encoding='utf-8'))
            if (ROOT / 'runs/p6/arm_status.json').exists() else {},
}
(ROOT / 'runs/p6/SESSION_STATE.json').write_text(json.dumps(state, indent=2),
                                                  encoding='utf-8')
print(json.dumps(state, indent=2))
"""


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


def build(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = [md(HEADER), code(SETUP)]
    for src, dst in SOURCE_FILES:
        body = (ROOT / src).read_text(encoding="utf-8")
        cells.append(md(f"Source: `{src}`"))
        cells.append(code(f"%%writefile /kaggle/working/dflite/{dst}\n" + body))
    cells += [
        md(VERIFY), code(VERIFY_CODE),
        md(SELFTEST), code(SELFTEST_CODE),
        md(TRAIN),
        code(TRAIN_CODE
             .replace("__ARMS__", repr(ARMS))
             .replace("__FT_STEPS__", str(FT_STEPS))
             .replace("__FT_LR__", FT_LR)
             .replace("__FT_WARMUP__", str(FT_WARMUP))
             .replace("__BATCH__", str(BATCH))
             .replace("__ACCUM__", str(ACCUM))
             .replace("__SEED__", str(SEED))
             .replace("__MAX_MINUTES__", str(MAX_MINUTES_PER_ARM))
             .replace("__BUDGET__", str(SESSION_BUDGET_MIN))),
        md(READ), code(READ_CODE),
        md(MANIFEST), code(MANIFEST_CODE),
    ]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"}},
        "nbformat": 4, "nbformat_minor": 5}
    (out_dir / "p6_ul.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = {
        # THE SLUG IS DERIVED FROM THE TITLE, NOT FROM THIS `id`.
        #
        # Kaggle's own warning on the first push:
        #   "Your kernel title does not resolve to the specified id. This may
        #    result in surprising behavior."
        # MEASURED: the kernel was created at
        #   karthikeyanv2k/p6-anti-repetition-penalty
        # and NOT at the declared karthikeyanv2k/p6-ul. `kaggle kernels list`
        # shows the former; `kaggle kernels status karthikeyanv2k/p6-ul`
        # answers "Permission 'kernels.get' was denied ... wrong kernel slug".
        #
        # So the `id` is now the slug the title actually produces. The
        # notebook FILE is still p6_ul.ipynb (a filename, not a slug), and
        # the local build script is still build_p6_kernel.py.
        #
        # scripts/p6_push_check.py now CHECKS this - a title that does not
        # slugify to the declared id is a failure - so the mismatch cannot
        # come back. It is the same lesson as the corpus slug: Kaggle has
        # two namespaces and its error messages do not name the one you
        # actually broke.
        "id": "karthikeyanv2k/p6-anti-repetition-penalty",
        "title": "P6 anti-repetition penalty",
        "code_file": "p6_ul.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "kernel_sources": [],
        "dataset_sources": [
            "karthikeyanv2k/p6-lm44m-pretrain-data",
            "karthikeyanv2k/p4-craft-ckpts",
        ],
        "notes": ("P6 (P6_PREREG.json + amendment A5): four fine-tune arms from "
                  "the craft checkpoint, lambda ladder 0/16/64/64 at k=8/8/8/16 "
                  "(A2 moved 4->64 and A3 16->64 by amendment A4), "
                  "2x T4 DDP, 2000 steps x 32768 tokens each, then the "
                  "registered generation + circuit read."),
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2),
                                                   encoding="utf-8")
    print(f"wrote {out_dir/'p6_ul.ipynb'} ({len(cells)} cells)")
    print(f"wrote {out_dir/'kernel-metadata.json'}")
    for src, _ in SOURCE_FILES:
        h = hashlib.sha256((ROOT / src).read_bytes()).hexdigest()
        print(f"  {src:36s} {h}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "kaggle/push_p6"))
    args = ap.parse_args()
    build(Path(args.out))


if __name__ == "__main__":
    main()
