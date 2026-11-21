"""Selftest for infra B2: checkpoints must save the LIVE model's config.

The old CPT save wrote `ck["config"]` (the base checkpoint's config). This test
makes the stale config genuinely disagree with the model and asserts that the
saved file carries the live config, not the stale one, and that a
mismatched state/config pair is rejected instead of written.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.gpt import GPT, GPTConfig  # noqa: E402
from train.ckpt_utils import (assert_config_matches_state, config_dict,  # noqa: E402
                              load_checkpoint, save_checkpoint)

FAILS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def expect_raises(name: str, fn, needle: str) -> None:
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - the message is the assertion
        ok = needle in str(e)
        check(name, ok, f"raised {type(e).__name__}: {e}")
    else:
        check(name, False, "did not raise")


def main() -> None:
    # The live model was resized to 20 characters...
    live_cfg = GPTConfig(vocab_size=20, block_size=32, n_layer=2, n_head=2,
                         n_embd=32)
    model = GPT(live_cfg)
    # ...but the base checkpoint this CPT run started from still says 19.
    stale_cfg = asdict(GPTConfig(vocab_size=19, block_size=32, n_layer=2,
                                 n_head=2, n_embd=32))

    print("== live config is what gets saved ==")
    check("config_dict(model) is the live config",
          config_dict(model)["vocab_size"] == 20)
    check("the stale dict really disagrees",
          stale_cfg["vocab_size"] == 19)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ckpt.pt"
        blob = save_checkpoint(path, model, chars=[f"c{i}" for i in range(20)],
                               step=7, extra={"cpt": {"note": "selftest"}})
        check("saved config vocab is 20", blob["config"]["vocab_size"] == 20)
        check("saved extra preserved",
              blob.get("cpt", {}).get("note") == "selftest")
        check("file exists", path.exists())

        back = load_checkpoint(path)
        check("reloaded config vocab is 20", back["config"]["vocab_size"] == 20)
        check("reloaded chars length 20", len(back["chars"]) == 20)
        check("reloaded step preserved", back["step"] == 7)

    print("== mismatches are refused, not written ==")
    expect_raises(
        "stale config (19) vs model state (20) is rejected",
        lambda: assert_config_matches_state(model.state_dict(), stale_cfg),
        "tok_emb.weight has shape")
    expect_raises(
        "wrong depth is rejected",
        lambda: assert_config_matches_state(
            model.state_dict(), {**asdict(live_cfg), "n_layer": 3}),
        "n_layer")
    bad_state = {k: v for k, v in model.state_dict().items()
                 if not k.startswith("blocks.1.")}
    expect_raises(
        "missing block is rejected",
        lambda: assert_config_matches_state(
            bad_state, asdict(live_cfg)),
        "n_layer")

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {FAILS}")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
