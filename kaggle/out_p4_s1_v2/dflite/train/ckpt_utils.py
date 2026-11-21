"""Checkpoint save with a config/tensor consistency assertion (infra B2).

The pre-fix CPT code saved `ck["config"]` -- the **base** checkpoint's config --
instead of the config the model being saved was actually built with:

    torch.save({"model": model.state_dict(), "config": ck["config"], ...})

Today those two dictionaries happen to be equal, so the bug was silent. It stops
being silent the moment a CPT variant changes a structural field (vocabulary
resize, block size, width, depth): the checkpoint would then carry metadata that
disagrees with its own tensors, and every reader builds the model from that
metadata, so the load fails or silently reads the wrong shapes.

This module makes the live model's config authoritative and refuses to write a
checkpoint whose state dict does not match it.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Mapping

import torch


def config_dict(model_or_cfg) -> dict:
    """The config the model was built with, as a plain dict."""
    cfg = getattr(model_or_cfg, "cfg", model_or_cfg)
    if not hasattr(cfg, "__dataclass_fields__"):
        raise TypeError(f"expected a GPTConfig, got {type(cfg).__name__}")
    return asdict(cfg)


def assert_config_matches_state(state: Mapping[str, torch.Tensor],
                                cfg: Mapping[str, object]) -> None:
    """Fail loudly if the tensors cannot belong to a model with this config.

    Only structural fields are checked; training-only fields (dropout, z-loss)
    have no footprint in the state dict.
    """
    def shape(key: str) -> tuple[int, ...]:
        if key not in state:
            raise ValueError(f"state dict is missing {key!r}")
        return tuple(state[key].shape)

    vocab, embd = int(cfg["vocab_size"]), int(cfg["n_embd"])
    for key in ("tok_emb.weight", "lm_head.weight"):
        if shape(key) != (vocab, embd):
            raise ValueError(
                f"{key} has shape {shape(key)}, but config says "
                f"(vocab_size={vocab}, n_embd={embd})")
    if "lm_head.weight" in state and "tok_emb.weight" in state:
        if state["lm_head.weight"].data_ptr() != state["tok_emb.weight"].data_ptr():
            # not fatal (some checkpoints untie the head), but say so
            pass

    n_layer = int(cfg["n_layer"])
    found = {int(k.split(".")[1]) for k in state
             if k.startswith("blocks.") and k.split(".")[1].isdigit()}
    if found != set(range(n_layer)):
        raise ValueError(f"state dict has blocks {sorted(found)}, "
                         f"but config says n_layer={n_layer}")


def save_checkpoint(path: str | Path,
                    model: torch.nn.Module,
                    *,
                    chars: Iterable[str] | None = None,
                    step: int | None = None,
                    extra: Mapping[str, object] | None = None) -> dict:
    """Write a checkpoint whose `config` is the live model's config, and verify it.

    `chars` is optional: a character-level model carries its alphabet in the
    checkpoint, while a BPE model (the 44M English base) carries a tokenizer
    FILE reference in `extra["tokenizer"]` instead and has no `chars` key at
    all. The key is then simply absent, which is exactly how the 44M base
    checkpoint itself is stored.

    Returns the saved blob (useful for tests).
    """
    cfg = config_dict(model)
    state = model.state_dict()
    assert_config_matches_state(state, cfg)
    blob: dict = {
        "model": state,
        "config": cfg,
        "step": step,
    }
    if chars is not None:
        blob["chars"] = list(chars)
    if extra:
        blob.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, path)
    return blob


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    """Load, then check the stored config against the stored tensors."""
    ck = torch.load(Path(path), map_location=map_location, weights_only=False)
    assert_config_matches_state(ck["model"], ck["config"])
    return ck
