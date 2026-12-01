"""DIAGNOSE: why did `datasets create` fail? Show the real exception.

The Kaggle CLI prints "Authentication required" for ANY failure, including
a 401 from one endpoint family while a sibling answers 200. This calls the
SDK directly, with the same per-account environment scripts/kag.py builds,
and prints the traceback.
"""
import json
import os
import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kag  # noqa: E402

folder = str(ROOT / "kaggle" / "push_p8_bundle")
env, tmpdir = kag._child_env("main")
for k, v in env.items():
    if k.startswith("KAGGLE"):
        os.environ[k] = v

from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402

api = KaggleApi()
try:
    api.authenticate()
    print("authenticate(): OK")
except Exception:
    print("authenticate() FAILED:")
    traceback.print_exc()

try:
    resp = api.dataset_create_new(folder, public=True, dir_mode="zip",
                                  quiet=False)
    print("result:", getattr(resp, "status", None),
          getattr(resp, "error", None),
          getattr(resp, "ref", None))
except Exception:
    print("dataset_create_new FAILED:")
    traceback.print_exc()
finally:
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
