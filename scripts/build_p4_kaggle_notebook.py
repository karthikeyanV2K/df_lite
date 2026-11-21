"""Build one P4 craft-run kernel (one Kaggle session per notebook version).

The notebook source is IDENTICAL for every session; what differs is what it
finds on /kaggle/input:

  session 1  no `lm126m_craft/ckpt.pt` on the mount  -> fresh from-scratch run
  session 2+ `lm126m_craft/ckpt.pt` on the mount     -> copy it into the run
             dir and continue with --resume (model, optimizer, scaler and the
             per-rank torch/numpy RNG states are restored by train/pretrain.py)

Each session stops cleanly at `--max_minutes 650` and checkpoints. When the
schedule reaches step 45,000 (P4_PREREG.json amendment A3: 1,474,560,000
tokens, exactly the 44M base's budget, because the measured 19,698 tok/s makes
the registered 61,035 steps project to 28.2 h) the same session runs the
registered read.

Usage (session 1):
    python scripts/build_p4_kaggle_notebook.py \
        --kernel_id karthikeyanv2k/p4-craft-s1 --title "P4 craft s1" \
        --session s1 --out_dir kaggle/push_p4_s1

Usage (session 2, after s1's version has completed):
    python scripts/build_p4_kaggle_notebook.py \
        --kernel_id karthikeyanv2k/p4-craft-s2 --title "P4 craft s2" \
        --session s2 --resume_from karthikeyanv2k/p4-craft-s1 \
        --out_dir kaggle/push_p4_s2
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "/kaggle/working/dflite"
TARGET_STEPS = 45000          # P4_PREREG.json amendment A3 (measured throughput):
                              # 45,000 x 32,768 = 1,474,560,000 tokens, exactly
                              # the 44M base's budget (45,000 steps, same batch)
PEAK_GPU_H = 22.0             # probe gate: projected total GPU-hours ceiling
TOK_SHA = hashlib.sha256(
    (ROOT / "kaggle/out_data/pretrain_data/tokenizer.json").read_bytes()).hexdigest()

SOURCES = [
    "model/gpt.py",
    "train/pretrain.py",
    "train/cpt_bpe.py",
    "train/ckpt_utils.py",
    "eval/batchgen.py",
    "eval/p3_eval.py",
    "eval/sample_text.py",
]


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": src.splitlines(keepends=True)}


def writefile_cell(dest: str, rel: str) -> dict:
    return code_cell(f"%%writefile {dest}\n"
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


def ckpt_sha_check() -> str:
    """Assert the mounted craft checkpoint is the registered bytes, if known.

    data/p4_ckpt_sha.json is written when the checkpoint is exported from a
    finished session (see A6); sessions before that exist simply omit it.
    """
    p = ROOT / "data/p4_ckpt_sha.json"
    if not p.exists():
        return ""
    sha = json.loads(p.read_text(encoding="utf-8"))["ckpt_sha256"]
    return (f"    assert resume_meta['sha256'] == '{sha}', (\n"
            f"        'the mounted checkpoint is not the registered bytes '\n"
            f"        f'(got {{resume_meta[\"sha256\"]}}, want {sha})')\n")


HEADER = """# P4 craft run — session `__SESSION__`

A ~126M-parameter from-scratch English model (16 layers, 768 wide, 16k BPE),
trained on the existing 2B-token corpus, on one free Kaggle account with
2x T4. Registered in `P4_PREREG.json` **before** this kernel ran.

This notebook is the same source for every session. Behaviour is decided by
what is mounted:

- **no** `lm126m_craft/ckpt.pt` under `/kaggle/input` -> fresh run;
- a `lm126m_craft/ckpt.pt` -> copy it in and `--resume` (model + optimizer +
  scaler + per-rank RNG states).

The session stops cleanly at `--max_minutes 650` and checkpoints. If the
schedule reaches step `__TARGET_STEPS__`, this same session runs the
registered read. Otherwise the checkpoint is the resume point for the next
session (new notebook version, this kernel as a `kernel_source`).

**Inputs:** `karthikeyanv2k/lm44m-pretrain-data` (corpus kernel),
`karthikeyanv2k/lm44m-s2` (44M base checkpoint, for the harmonized
comparison and the descriptive reversal read only), and the frozen read set
`karthikeyanv2k/p3-common`. Every input is sha256-verified before training.

Kernel id: `__KERNEL__`
"""

ENV_CELL = """import os, pathlib, time, torch
BASE = '__BASE__'
for d in ('model', 'train', 'data', 'eval', 'runs', 'runs/p4_eval'):
    pathlib.Path(BASE, d).mkdir(parents=True, exist_ok=True)
STARTED_AT = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
print('P4 KERNEL START session=__SESSION__ kernel=__KERNEL__ at', STARTED_AT)
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      'devices', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  gpu {i}: {props.name}  {props.total_memory / 1e9:.1f} GB')
assert torch.cuda.is_available(), 'no GPU: this kernel needs CUDA'
assert torch.cuda.device_count() == 2, (
    f'expected 2 T4s (T4 x2), found {torch.cuda.device_count()}; '
    'push with machine_shape=NvidiaTeslaT4 and check the account GPU quota')
print('CUDA_VISIBLE_DEVICES=', os.environ.get('CUDA_VISIBLE_DEVICES'))
"""

INPUT_CELL = """import hashlib, json, pathlib, shutil, time
root = pathlib.Path('/kaggle/input')
print('mounts:')
for p in sorted(root.iterdir()):
    print(' ', p)

def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()

tok_hits = [p for p in sorted(root.glob('**/pretrain_data/tokenizer.json'))
            if (p.parent / 'train.bin').exists()]
ck_hits = sorted(root.glob('**/lm44m_s1/ckpt.pt'))
res_hits = (sorted(root.glob('**/lm126m_craft/ckpt.pt'))
            or sorted(root.glob('**/craft_ckpt.pt')))
print('corpus tokenizer:', tok_hits)
print('44M base ckpt  :', ck_hits)
print('resume ckpt    :', res_hits)
# The filter matters from session 2 on: a previous session's output also
# carries a copy of the repaired tokenizer, but no train.bin next to it.
assert len(tok_hits) == 1, f'expected exactly ONE corpus tokenizer, got {tok_hits}'
assert len(ck_hits) == 1, f'expected exactly ONE 44M base ckpt, got {ck_hits}'
assert len(res_hits) <= 1, f'more than one resume ckpt: {res_hits}'
CORPUS = tok_hits[0].parent
BASE_CKPT = ck_hits[0]
RESUME_DIR = res_hits[0].parent if res_hits else None

# Phase-2 wrote the tokenizer with decoder=None (decode joins tokens with
# spaces). The registered file is the same vocab/merges with an empty Sequence
# decoder; this transform reproduces it byte for byte (asserted below).
TOK = pathlib.Path(BASE, 'pretrain_data/tokenizer.json')
TOK.parent.mkdir(parents=True, exist_ok=True)
raw = json.loads((CORPUS / 'tokenizer.json').read_text(encoding='utf-8'))
raw['decoder'] = {'type': 'Sequence', 'decoders': []}
TOK.write_text(json.dumps(raw, ensure_ascii=False), encoding='utf-8')
print('tokenizer repaired ->', TOK, TOK.stat().st_size, 'bytes')

PINNED = __PINNED__
PATHS = {
    'pretrain_data/tokenizer.json': TOK,
    'pretrain_data/train.bin': CORPUS / 'train.bin',
    'pretrain_data/val.bin': CORPUS / 'val.bin',
    'pretrain_data/meta.json': CORPUS / 'meta.json',
    'base/lm44m_s1_ckpt.pt': BASE_CKPT,
}
t0 = time.time()
for rel, spec in PINNED.items():
    p = PATHS[rel]
    n = p.stat().st_size
    got = sha256_file(p)
    ok = (n == spec['bytes']) and (got == spec['sha256'])
    print(f'  {rel:28s} {n:>13,d}  {got[:16]}...  {"OK" if ok else "MISMATCH"}',
          flush=True)
    assert ok, f'{rel} is not the registered input'
tok_sha = PINNED['pretrain_data/tokenizer.json']['sha256']
print(f'INPUT OK ({len(PINNED)} files, {time.time() - t0:.0f}s)')
if RESUME_DIR is not None:
    print('RESUME INPUT:', RESUME_DIR)
"""

PROBE_CELL = """# Registered gate G2/V2: 120 steps single-GPU vs 120 steps 2-GPU DDP, same
# model and data. The 2-GPU run is TWO processes launched with explicit
# RANK/WORLD_SIZE env vars, not torchrun: on this Kaggle image torchrun's
# child command resolved to the interpreter binary itself and died with an
# ELF/SyntaxError before any training. Each process sees exactly one GPU via
# CUDA_VISIBLE_DEVICES, so inside it the device is cuda:0.
import json, os, re, shutil, socket, subprocess, sys, threading, time
ROOT = pathlib.Path(BASE)
BATCH, BLOCK, ACCUM = 8, 1024, 2      # effective 32,768 tokens/step on 2 GPUs
FILTER = ('step ', 'EVAL', 'resumed', 'time budget', 'DONE', 'Error',
          'Traceback', 'initial')

def parse_tok_s(path):
    vals = [int(m.replace(',', '')) for m in
            re.findall(r'tok/s ([\\d,]+)',
                       path.read_text(encoding='utf-8', errors='replace'))]
    assert vals, f'no tok/s lines in {path}'
    tail = sorted(vals[-3:])
    return tail[len(tail) // 2], vals

def run_one(args, log, env):
    t0 = time.time()
    with open(log, 'w', encoding='utf-8') as f:
        p = subprocess.Popen([sys.executable, '-u', 'train/pretrain.py'] + args,
                             cwd=ROOT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            f.write(line)
            if any(k in line for k in FILTER):
                print(line.rstrip()[:170], flush=True)
        rc = p.wait()
    return rc, time.time() - t0

def run_ddp(args, tag):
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
                print(f'[r{rank}] ' + line.rstrip()[:160], flush=True)

    for r in (0, 1):
        env = dict(os.environ, RANK=str(r), WORLD_SIZE='2', LOCAL_RANK='0',
                   MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port),
                   CUDA_VISIBLE_DEVICES=str(r), OMP_NUM_THREADS='1',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        f = open(ROOT / 'runs' / f'{tag}_rank{r}.log', 'w', encoding='utf-8')
        p = subprocess.Popen([sys.executable, '-u', 'train/pretrain.py'] + args,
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

COMMON = ['--data', str(CORPUS),
          '--n_layer', '16', '--n_head', '12', '--n_embd', '768',
          '--block_size', str(BLOCK), '--batch_size', str(BATCH),
          '--accum', str(ACCUM),
          '--steps', '120', '--lr', '6e-4', '--warmup', '1000',
          '--eval_every', '100000', '--save_every', '0', '--log_every', '20',
          '--seed', '777123', '--tokenizer', str(TOK)]
env1 = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1',
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')

def fail_tail(*logs):
    for log in logs:
        txt = pathlib.Path(log).read_text(encoding='utf-8', errors='replace')
        print(f'--- {log} (tail) ---')
        print(chr(10).join(txt.splitlines()[-25:]), flush=True)

if RESUME_DIR is not None:
    # A resume session does NOT re-run the probe (amendment A4): the gate is a
    # property of the execution plan, already measured on a fresh start, and
    # 2 x 3.5 min of probe would be quota spent re-measuring a known number.
    # The numbers ride along in the previous session's output.
    prev_probe = RESUME_DIR.parent / 'probe.json'
    if prev_probe.exists():
        probe = json.loads(prev_probe.read_text(encoding='utf-8'))
        probe['reused_from'] = str(prev_probe)
        print('PROBE REUSED (resume session):', json.dumps(probe, indent=2))
    else:
        # p4-craft-s2's output has no probe.json: a resume session reuses the
        # mounted file but does not rewrite it, so the copy stops after one
        # hop. The gate was measured and passed on the fresh start (A4); its
        # absence here is recorded, not treated as a failure.
        probe = {'reused': False,
                 'reason': 'no probe.json in the mounted session output; '
                           'the gate ran on the fresh-start session only',
                 'gate_session': 'karthikeyanv2k/p4-craft-s1 (fresh start)'}
        print('PROBE NOT ON MOUNT; gate already passed on the fresh start:',
              json.dumps(probe))
else:
    rc1, wall1 = run_one(COMMON + ['--device', 'cuda', '--out', 'runs/probe_1gpu'],
                         ROOT / 'runs/probe_1gpu.log', env1)
    if rc1 != 0:
        fail_tail(ROOT / 'runs/probe_1gpu.log')
    assert rc1 == 0, 'single-GPU probe failed; see runs/probe_1gpu.log'
    t1, all1 = parse_tok_s(ROOT / 'runs/probe_1gpu.log')

    t0 = time.time()
    rcs = run_ddp(COMMON + ['--device', 'cuda', '--out', 'runs/probe_2gpu'], 'probe')
    wall2 = time.time() - t0
    if rcs != [0, 0]:
        fail_tail(ROOT / 'runs/probe_rank0.log', ROOT / 'runs/probe_rank1.log')
    assert rcs == [0, 0], f'DDP probe failed: ranks {rcs}'
    t2, all2 = parse_tok_s(ROOT / 'runs/probe_rank0.log')

    ratio = t2 / t1
    proj_h = __TARGET_STEPS__ * BATCH * BLOCK * ACCUM * 2 / t2 / 3600.0
    probe = {
        'single_gpu_tok_s': t1, 'ddp2_tok_s': t2, 'ddp_speedup': ratio,
        'single_gpu_wall_s': wall1, 'ddp2_wall_s': wall2,
        'single_gpu_tok_s_all': all1, 'ddp2_tok_s_all': all2,
        'projected_total_gpu_h': proj_h, 'target_steps': __TARGET_STEPS__,
        'ceiling_gpu_h': __PEAK_H__, 'need_speedup': 1.6,
        'verdict': 'PASS' if (ratio >= 1.6 and proj_h <= __PEAK_H__) else 'FAIL',
    }
    (ROOT / 'runs/probe.json').write_text(json.dumps(probe, indent=2),
                                          encoding='utf-8')
    print(json.dumps(probe, indent=2))
for d in ('runs/probe_1gpu', 'runs/probe_2gpu'):
    shutil.rmtree(ROOT / d, ignore_errors=True)
if RESUME_DIR is None and probe['verdict'] != 'PASS':
    # Only a fresh start decides the gate (A4); a resume session's `probe`
    # may be the reused numbers or the recorded absence of them.
    raise SystemExit(
        'PROBE_GATE_FAILED: ddp_speedup=%.2fx (need >=1.60x), projected=%.1f h '
        '(need <=%.0f h). No long run was started; the numbers are in '
        'runs/probe.json.' % (probe['ddp_speedup'],
                              probe['projected_total_gpu_h'], __PEAK_H__))

if RESUME_DIR is None:
    # Clean-stop smoke. The stop path is a file handshake with no collective
    # in it, and kernel v5 died at exactly the point this test covers (a
    # per-step broadcast deadlocked against DDP's reducer stream for 10 min).
    # A 200-step cap with a 0.25-minute budget makes the marker fire around
    # step 60: both ranks must exit 0, the log must show the marker, and the
    # checkpoint must agree with the step the log reports.
    smoke = list(COMMON)
    smoke[smoke.index('--steps') + 1] = '200'
    smoke += ['--max_minutes', '0.25', '--device', 'cuda',
              '--out', 'runs/smoke_stop']
    rcs = run_ddp(smoke, 'smoke_stop')
    if rcs != [0, 0]:
        fail_tail(ROOT / 'runs/smoke_stop_rank0.log',
                  ROOT / 'runs/smoke_stop_rank1.log')
    assert rcs == [0, 0], f'clean-stop smoke failed: ranks {rcs}'
    txt = (ROOT / 'runs/smoke_stop_rank0.log').read_text(
        encoding='utf-8', errors='replace')
    assert 'stop marker reached at step' in txt, \
        'the clean-stop marker never fired; the long run would only stop at the step cap'
    stop_step = int(re.search(r'stop marker reached at step (\\d+)', txt).group(1))
    assert 0 < stop_step < 200, f'smoke stopped at step {stop_step}, expected the marker'
    ck = torch.load(ROOT / 'runs/smoke_stop/ckpt.pt', map_location='cpu',
                    weights_only=False)
    assert int(ck.get('step', -1)) == stop_step, \
        f'checkpoint step {ck.get("step")} != logged stop step {stop_step}'
    del ck
    shutil.rmtree(ROOT / 'runs/smoke_stop', ignore_errors=True)
    probe['stop_smoke'] = {'stop_step': stop_step, 'ranks_rc': rcs}
    (ROOT / 'runs/probe.json').write_text(json.dumps(probe, indent=2),
                                          encoding='utf-8')
    print(f'STOP-PATH SMOKE PASS: both ranks exited 0 at step {stop_step}')
print('PROBE GATE PASS' + ('' if RESUME_DIR is None else ' (gate reused)'))
"""

TRAIN_CELL = """import json, os, shutil, subprocess, sys, time
ROOT = pathlib.Path(BASE)
RUN = ROOT / 'runs/lm126m_craft'
RUN.mkdir(parents=True, exist_ok=True)
resume_meta = None
if RESUME_DIR is not None:
    # Session outputs keep the trainer's own names under lm126m_craft/; the
    # A6 dataset export prefixes them with craft_ because the CLI skips
    # subfolders. Either way the destination uses the trainer's names.
    src_names = ['ckpt.pt', 'rng_rank0.pt', 'rng_rank1.pt']
    if not all((RESUME_DIR / n).exists() for n in src_names):
        src_names = ['craft_ckpt.pt', 'craft_rng_rank0.pt',
                     'craft_rng_rank1.pt']
    for name in src_names:
        src = RESUME_DIR / name
        assert src.exists(), f'resume input missing: {src}'
        shutil.copy2(src, RUN / name.replace('craft_', ''))
    prev = torch.load(RUN / 'ckpt.pt', map_location='cpu', weights_only=False)
    resume_meta = {
        'from': str(RESUME_DIR), 'step': prev.get('step'),
        'final_val_loss': prev.get('final_val_loss'),
        'bytes': (RUN / 'ckpt.pt').stat().st_size,
        'sha256': sha256_file(RUN / 'ckpt.pt'),
        'tokenizer_sha256': (prev.get('tokenizer') or {}).get('sha256'),
    }
    del prev
    assert resume_meta['tokenizer_sha256'] == tok_sha, (
        f"resume checkpoint was trained with tokenizer "
        f"{resume_meta['tokenizer_sha256']}, expected {tok_sha}")
    print('RESUMING from step', resume_meta['step'], 'via', RESUME_DIR)
__CKPT_SHA_CHECK__
else:
    print('FRESH START (no lm126m_craft/ckpt.pt under /kaggle/input)')

if resume_meta is not None and int(resume_meta['step']) >= __TARGET_STEPS__:
    # The schedule is already complete: this session exists only to run the
    # read that the previous session could not. Do NOT re-run training and do
    # NOT rewrite the checkpoint -- the mounted bytes stay the registered
    # artefact, and its sha (recorded above) is what the read scores.
    final_step = int(resume_meta['step'])
    final_val = resume_meta.get('final_val_loss')
    wall_min = 0.0
    print(f'NO TRAINING: checkpoint already at step {final_step} >= '
          f'{__TARGET_STEPS__}; going straight to the read')
else:
    cmd_args = ['--data', str(CORPUS), '--out', str(RUN),
                '--n_layer', '16', '--n_head', '12', '--n_embd', '768',
                '--block_size', '1024', '--batch_size', '8', '--accum', '2',
                '--steps', '__TARGET_STEPS__', '--lr', '6e-4', '--warmup', '1000',
                '--z_loss', '1e-4', '--weight_decay', '0.1', '--grad_clip', '1.0',
                '--eval_every', '1000', '--eval_batches', '20', '--log_every', '50',
                '--save_every', '1000', '--seed', '424243', '--device', 'cuda',
                '--tokenizer', str(TOK), '--max_minutes', '650']
    if RESUME_DIR is not None:
        cmd_args.append('--resume')
    print('+ python train/pretrain.py', ' '.join(cmd_args), flush=True)

    t0 = time.time()
    ranks_rc = run_ddp(cmd_args, 'train___SESSION__')
    wall_min = (time.time() - t0) / 60.0
    print(f'ranks rc={ranks_rc} wall={wall_min:.1f} min')
    if ranks_rc != [0, 0]:
        fail_tail(ROOT / 'runs' / 'train___SESSION___rank0.log',
                  ROOT / 'runs' / 'train___SESSION___rank1.log')
        raise SystemExit(f'training failed: ranks {ranks_rc}')

ck = torch.load(RUN / 'ckpt.pt', map_location='cpu', weights_only=False)
final_step = int(ck.get('step', 0))
final_val = ck.get('final_val_loss')
del ck
assert final_step == int(resume_meta['step'] if resume_meta else final_step)
print(f'SESSION END step={final_step}/{__TARGET_STEPS__} '
      f'val_loss={final_val} wall_min={wall_min:.1f}')
"""

READ_CELL = """# The registered read runs ONCE, in the session whose checkpoint reaches the
# target step. Greedy, batch 16, max_new 40, --stop_all_newlines ON (218 stop
# tokens), first 100 rows of each of the 16 cells. P3's read had this OFF, so
# the base is re-read here with the SAME setting for a like-for-like number.
import json, subprocess, sys
ROOT = pathlib.Path(BASE)
RUN = ROOT / 'runs/lm126m_craft'
OUT = ROOT / 'runs/p4_eval'
OUT.mkdir(parents=True, exist_ok=True)
FINAL = __TARGET_STEPS__

if final_step < FINAL:
    print(f'NO READ: checkpoint step {final_step} < {FINAL}.')
    print('This checkpoint is the resume point for the next session.')
    read_meta = {'read': False, 'reason': 'schedule not finished',
                 'step': final_step}
else:
    # The notebook process runs with /kaggle/working on sys.path, not BASE:
    # kernel p4-craft-s2 v1 finished the whole schedule and then died here on
    # `ModuleNotFoundError: No module named 'train'`. The evaluator scripts
    # never hit this because they run as subprocesses with cwd=BASE.
    sys.path.insert(0, str(ROOT))
    import torch
    from train.pretrain import PackedCorpus
    from train.cpt_bpe import english_val_loss
    from model.gpt import GPT, GPTConfig

    def load(path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        cfg = GPTConfig(**ck['config'])
        m = GPT(cfg).to('cuda')
        m.load_state_dict(ck['model'])
        m.eval()
        step = ck.get('step')
        del ck
        return m, step

    val_corpus = PackedCorpus(CORPUS / 'val.bin', 1024)
    craft, cstep = load(RUN / 'ckpt.pt')
    craft_loss = english_val_loss(craft, val_corpus, 'cuda', 20, seed=12345)
    del craft
    torch.cuda.empty_cache()
    base, bstep = load(BASE_CKPT)
    base_loss = english_val_loss(base, val_corpus, 'cuda', 20, seed=12345)
    del base
    torch.cuda.empty_cache()
    delta = craft_loss - base_loss
    v1 = (craft_loss <= 3.35) and (delta <= -0.15)
    val_out = {
        'estimator': 'train.cpt_bpe.english_val_loss: 20 single 1024-token '
                     'val.bin windows, seed 12345, CE only, no z-loss',
        'craft': {'ckpt': str(RUN / 'ckpt.pt'), 'step': cstep,
                  'val_loss': craft_loss},
        'base': {'ckpt': str(BASE_CKPT), 'step': bstep,
                 'val_loss': base_loss},
        'delta_craft_minus_base': delta,
        'v1_threshold': {'craft_max': 3.35, 'delta_max': -0.15},
        'v1_pass': v1,
    }
    (OUT / 'val_loss.json').write_text(json.dumps(val_out, indent=2),
                                       encoding='utf-8')
    print('HARMONIZED VAL LOSS', json.dumps(val_out, indent=2))

    def call(cmd):
        print('+', ' '.join(cmd), flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        assert rc == 0, f'command failed rc={rc}: {cmd}'
        return rc

    call([sys.executable, 'eval/sample_text.py',
          '--ckpt', str(RUN / 'ckpt.pt'), '--tokenizer', str(TOK),
          '--out', str(OUT / 'samples.json'), '--max_new', '200',
          '--seed', '777123', '--device', 'cuda'])

    call([sys.executable, 'eval/p3_eval.py',
          '--ckpts', f'craft={RUN / "ckpt.pt"}', f'base={BASE_CKPT}',
          '--data', 'data/p3_common', '--tokenizer', str(TOK),
          '--limit', '100', '--batch_size', '16', '--max_new', '40',
          '--stop_all_newlines', '--device', 'cuda',
          '--out', str(OUT / 'reversal_read.json')])

    rd = json.loads((OUT / 'reversal_read.json').read_text(encoding='utf-8'))
    nl = sum(1 for m in rd['models'].values()
             for cell in m['results'].values()
             for pred in cell['pred'] if chr(10) in pred)
    total = sum(cell['n'] for m in rd['models'].values()
                for cell in m['results'].values())
    read_meta = {'read': True, 'step': cstep, 'newline_predictions': nl,
                 'predictions': total, 'newline_rate': nl / max(1, total),
                 'v4_pass': nl / max(1, total) <= 0.01,
                 'v1_pass': v1}
    (OUT / 'read_meta.json').write_text(json.dumps(read_meta, indent=2),
                                        encoding='utf-8')
    print('READ META', json.dumps(read_meta, indent=2))
"""

STATE_CELL = """import json, time
ROOT = pathlib.Path(BASE)
art = {}
for p in sorted((ROOT / 'runs').rglob('*')):
    if p.is_file() and p.suffix in ('.pt', '.json', '.log'):
        art[str(p.relative_to(ROOT))] = {
            'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
(ROOT / 'runs/artefact_manifest.json').write_text(
    json.dumps({'session': '__SESSION__', 'files': art}, indent=2),
    encoding='utf-8')
for k, v in art.items():
    print(f'  {k:48s} {v["bytes"]:>14,d}  {v["sha256"][:16]}...')

state = {
    'session': '__SESSION__', 'kernel': '__KERNEL__',
    'started_at': STARTED_AT,
    'finished_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'target_steps': __TARGET_STEPS__,
    'final_step': final_step,
    'complete': bool(final_step >= __TARGET_STEPS__),
    'resumed_from': resume_meta,
    'probe': probe,
    'read': read_meta,
    'next': ('none: schedule complete, run the analysis locally'
             if final_step >= __TARGET_STEPS__ else
             'push a new kernel version with __KERNEL__ as a kernel_source '
             'and the same notebook source'),
}
(ROOT / 'runs/SESSION_STATE.json').write_text(json.dumps(state, indent=2),
                                              encoding='utf-8')
print(json.dumps(state, indent=2))

# Inputs are reproducible from the datasets; keeping them in the output would
# multiply them across every later session's mounts (and the read set is
# 17 files that the next session re-materialises from p3-common).
shutil.rmtree(ROOT / 'data/p3_common', ignore_errors=True)
shutil.rmtree(ROOT / 'pretrain_data', ignore_errors=True)
print('P4 SESSION COMPLETE' if final_step >= __TARGET_STEPS__
      else 'P4 SESSION PARTIAL (resume point written)')
"""


def build(session: str, kernel: str, resume_from: str | None) -> dict:
    cells: list[dict] = []
    cells.append(md_cell(HEADER))
    cells.append(code_cell(ENV_CELL))
    for rel in SOURCES:
        cells.append(md_cell(f"Source: `{rel}`"))
        cells.append(writefile_cell(f"{BASE}/{rel}", rel))
    cells.append(md_cell(
        "## 1. Discover, repair and verify the inputs\n"
        "\n"
        "The corpus and the 44M base are read FROM THE MOUNT (no copy). The\n"
        "tokenizer is repaired to the registered decoder and must hash to\n"
        "`__TOKSHA__...`. A resume checkpoint, if present, is the previous\n"
        "session's output."))
    cells.append(code_cell(INPUT_CELL))
    cells.append(md_cell(
        "## 2. DDP probe (registered G2 / V2)\n"
        "\n"
        "120 steps single-GPU vs 120 steps 2-GPU DDP, same model and data.\n"
        "The gate requires >= 1.60x DDP speedup and a projected total run of\n"
        "<= __PEAK_H__ GPU-hours. If either fails the session stops here,\n"
        "before any long run is started."))
    cells.append(code_cell(PROBE_CELL))
    cells.append(md_cell(
        "## 3. The long run\n"
        "\n"
        "2x T4 DDP, 32,768 tokens/step, cosine to a 0.1x floor, clean stop at\n"
        "650 minutes. Resume restores model, optimizer, scaler and both\n"
        "ranks' RNG states."))
    cells.append(code_cell(TRAIN_CELL))
    cells.append(md_cell(
        "## 4. The registered read (final session only)\n"
        "\n"
        "Harmonized val loss for craft and base on the SAME device and the\n"
        "same 20 windows; 20 greedy + 20 temperature-1.0 samples; the reversal\n"
        "read on 100 rows/cell with the newline-complete stop set."))
    cells.append(code_cell(READ_CELL))
    cells.append(md_cell("## 5. Session state and artefact manifest"))
    cells.append(code_cell(STATE_CELL))

    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python"},
                       "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}

    pinned = json.loads((ROOT / "data/p3_input_hashes.json")
                        .read_text(encoding="utf-8"))["files"]
    readset = readset_manifest()
    subs = {
        "__BASE__": BASE,
        "__SESSION__": session,
        "__KERNEL__": kernel,
        "__TARGET_STEPS__": str(TARGET_STEPS),
        "__PEAK_H__": f"{PEAK_GPU_H:.1f}",
        "__TOKSHA__": TOK_SHA[:16],
        "__PINNED__": json.dumps(pinned, indent=4),
        "__READSET__": json.dumps(readset, indent=4),
        "__CKPT_SHA_CHECK__": ckpt_sha_check(),
    }
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        for k, v in subs.items():
            src = src.replace(k, v)
        cell["source"] = src.splitlines(keepends=True)

    # The read-set check is appended to the input cell (it needs `BASE`).
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if src.startswith("import hashlib, json, pathlib, shutil, time"):
            extra = (
                "\n\nREADSET = " + json.dumps(readset, indent=4) + "\n"
                "hits = [p for p in sorted(root.glob('**/test_D_len8.jsonl'))\n"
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
                "    src = RS_SRC / name\n"
                "    dst = read_root / rel\n"
                "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
                "    if not src.exists():\n"
                "        bad.append((rel, want, None))\n"
                "        continue\n"
                "    shutil.copy2(src, dst)\n"
                "    got = sha256_file(dst)\n"
                "    if got != want:\n"
                "        bad.append((rel, want, got))\n"
                "assert not bad, f'read set differs from the frozen bytes: {bad}'\n"
                "print('READ SET OK (17/17 sha256 identical)')\n")
            cell["source"] = (src + extra).splitlines(keepends=True)
    return nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel_id", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--session", required=True, help="s1, s2, ...")
    ap.add_argument("--resume_from", default=None,
                    help="kernel id whose output holds the checkpoint")
    ap.add_argument("--extra_dataset", action="append", default=[],
                    help="additional dataset_sources, e.g. a checkpoint "
                         "dataset when the producing kernel version errored "
                         "and cannot be attached (A6)")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    nb = build(args.session, args.kernel_id, args.resume_from)
    (out / "p4_craft.ipynb").write_text(json.dumps(nb, indent=1),
                                        encoding="utf-8")
    sources = ["karthikeyanv2k/lm44m-pretrain-data",
               "karthikeyanv2k/lm44m-s2"]
    if args.resume_from:
        sources.append(args.resume_from)
    meta = {
        "id": args.kernel_id,
        "title": args.title,
        "code_file": "p4_craft.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "kernel_sources": sources,
        "dataset_sources": ["karthikeyanv2k/p3-common"] + args.extra_dataset,
        "notes": (f"P4 craft run session {args.session} "
                  f"(P4_PREREG.json). 126M/16L/768d, 2x T4 DDP, clean stop at "
                  f"650 min, resume from {args.resume_from or 'scratch'}."),
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1),
                                              encoding="utf-8")
    print(f"wrote {out / 'p4_craft.ipynb'} "
          f"({(out / 'p4_craft.ipynb').stat().st_size / 1024:.1f} KB)")
    print(f"  kernel:  {args.kernel_id}")
    print(f"  session: {args.session}   resume_from: {args.resume_from}")
    print(f"  sources: {sources}")
    print(f"  target:  {TARGET_STEPS:,} steps  probe gate: 1.60x / "
          f"{PEAK_GPU_H:.0f} h")


if __name__ == "__main__":
    main()
