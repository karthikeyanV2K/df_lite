"""P8 driver: materialise the sources, then run the P8 cells in order.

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
DEST = {'src_train_pretrain_const.py': 'train/pretrain_const.py', 'src_train_pretrain.py': 'train/pretrain.py', 'src_model_gpt.py': 'model/gpt.py', 'src_train_ckpt_utils.py': 'train/ckpt_utils.py', 'src_train_cpt_bpe.py': 'train/cpt_bpe.py', 'src_eval_batchgen.py': 'eval/batchgen.py', 'src_eval_fast_sample.py': 'eval/fast_sample.py', 'src_eval_p3_eval.py': 'eval/p3_eval.py', 'src_scripts_p6_eval.py': 'scripts/p6_eval.py', 'src_scripts_p8_read.py': 'scripts/p8_read.py'}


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
        print(f"\n===== P8 CELL {i} =====", flush=True)
        exec(compile(src, f"<p8-cell-{i}>", "exec"), ns)
    print(f"\nP8 DRIVER DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
