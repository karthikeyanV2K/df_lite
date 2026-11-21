"""Batched greedy generation for the arithmetic evaluators (infra B7).

The evaluators used to generate one prompt at a time, which leaves most of the
GPU idle. This module batches prompts **of identical token length** only, so no
padding mask is required: with equal lengths there are no pad positions to
attend to, and each row's logits are computed from its own prefix alone. That
matters because the model has no attention padding mask yet (infra B4), and a
naive right-padded batch would silently change the answers.

Exactness: batched matmuls can differ from batch-1 matmuls in the last float
bits. Argmax is sensitive only when two logits are within that difference, so
the selftest checks token-for-token equality against the recorded batch-1 read.

Usage:
    from batchgen import generate_greedy
    outs = generate_greedy(model, id_seqs, max_new=6, stop_id=newline,
                           batch_size=32)
"""

from __future__ import annotations

from collections import defaultdict

import torch


@torch.no_grad()
def generate_greedy(model, id_seqs: list[list[int]], *, max_new: int,
                    stop_id: int | None = None,
                    stop_ids: set[int] | None = None,
                    batch_size: int = 32) -> list[list[int]]:
    """Greedy decode every prompt; returns the emitted token ids per prompt.

    Prompts are grouped by exact length, so batches never mix sequence lengths
    and no padding is introduced.

    `stop_id` is the single stop token (the bare newline, id 1). `stop_ids`
    optionally extends the stop set to every token whose decode contains a
    newline (registered for the P4 read): the gold answers are one line, so
    the FIRST newline ends the answer however it is encoded. With
    stop_ids=None the behaviour is byte-identical to the P3 read.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not id_seqs:
        return []

    device = next(model.parameters()).device
    block = model.cfg.block_size
    results: list[list[int] | None] = [None] * len(id_seqs)

    by_len: dict[int, list[int]] = defaultdict(list)
    for i, ids in enumerate(id_seqs):
        if not ids:
            raise ValueError(f"prompt {i} is empty")
        by_len[len(ids)].append(i)

    for length, order in sorted(by_len.items()):
        if length > block:
            # The model itself slices to the block; keep that behaviour, but
            # only ever batch prompts that are equally long.
            pass
        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            x = torch.tensor([id_seqs[i] for i in idxs], dtype=torch.long,
                             device=device)
            done = [False] * len(idxs)
            emitted: list[list[int]] = [[] for _ in idxs]

            for _ in range(max_new):
                logits, _ = model(x[:, -block:])
                nxt = logits[:, -1, :].argmax(dim=-1)
                rows = nxt.tolist()
                for j, tok in enumerate(rows):
                    if done[j]:
                        continue
                    if (stop_id is not None and tok == stop_id) or \
                       (stop_ids is not None and tok in stop_ids):
                        done[j] = True
                    else:
                        emitted[j].append(tok)
                if all(done):
                    break
                x = torch.cat([x, nxt.unsqueeze(1)], dim=1)
                if x.shape[1] >= block:
                    break

            for j, i in enumerate(idxs):
                results[i] = emitted[j]

    missing = [i for i, r in enumerate(results) if r is None]
    if missing:
        raise RuntimeError(f"no generation for prompts {missing[:5]}")
    return results  # type: ignore[return-value]
