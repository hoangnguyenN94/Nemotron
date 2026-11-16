# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sequence-chunked next-token log-probs for the Automodel training loss (same numbers, bounded memory).

NeMo-RL v0.8.0's ``model_utils.get_next_token_logprobs_from_logits`` chunks only its vocab-parallel path; the plain
path casts the whole ``[B, S, V]`` logits to float32, applies the training-time top-k / top-p mask and takes a full
``log_softmax``. With dynamic batching a micro-batch holds up to ``max_total_sequence_length`` tokens, so for a ~262k
vocabulary (Gemma 4) that is a multi-GiB allocation on top of the model. Here each chunk of
positions does the same three operations (float32 cast, NeMo-RL's own ``apply_top_k_top_p``, then
``logit[token] - logsumexp(logits)``, equal to ``log_softmax`` + ``gather``) under activation checkpointing, so the
float32 copy and the softmax never exist for the whole sequence; the backward pass recomputes one chunk at a time. Every
operation is per position, so chunking does not change any value. Vocab-parallel, context-parallel and sharded-DTensor
inputs keep NeMo-RL's own code.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable

import torch

CHUNK = int(os.environ.get("ANCHORED_LOGPROB_CHUNK", "2048"))

Filter = Callable[[torch.Tensor], torch.Tensor]


def _chunk_logprobs(logits: torch.Tensor, tokens: torch.Tensor, filt: Filter | None) -> torch.Tensor:
    x = logits.float()
    if filt is not None:
        x = filt(x)
    return x.gather(-1, tokens.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(x, dim=-1)


def chunked_next_token_logprobs(
    input_ids: torch.Tensor, next_token_logits: torch.Tensor, chunk: int = CHUNK, filt: Filter | None = None
) -> torch.Tensor:
    """``[B, S-1]`` float32 log-probs of ``input_ids[:, 1:]`` under ``next_token_logits[:, :-1]``, after ``filt``
    (a per-position logits mask, e.g. NeMo-RL's top-k / top-p) when given."""
    from torch.utils.checkpoint import checkpoint

    logits = next_token_logits[:, :-1]
    tokens = input_ids[:, 1:].to(logits.device)
    grad = torch.is_grad_enabled() and logits.requires_grad
    out = []
    for s in range(0, logits.shape[1], chunk):
        lc, tc = logits[:, s : s + chunk], tokens[:, s : s + chunk]
        out.append(checkpoint(_chunk_logprobs, lc, tc, filt, use_reentrant=False) if grad else _chunk_logprobs(lc, tc, filt))
    return torch.cat(out, dim=1) if out else logits.new_zeros(logits.shape[:2], dtype=torch.float32)


def install() -> bool:
    """Route NeMo-RL's plain path (incl. training-time top-k / top-p) through the chunked version. Idempotent; binds the
    call against the installed function's own signature, so it follows NeMo-RL's argument names."""
    if os.environ.get("ANCHORED_CHUNKED_LOGPROBS", "1") == "0":
        return False
    try:
        import nemo_rl.distributed.model_utils as mu
    except ImportError:  # NeMo-RL absent or stubbed (unit tests, data prep)
        return False
    try:
        from nemo_rl.algorithms.logits_sampling_utils import apply_top_k_top_p, need_top_k_or_top_p_filtering
    except ImportError:
        apply_top_k_top_p = getattr(mu, "apply_top_k_top_p", None)
        need_top_k_or_top_p_filtering = getattr(mu, "need_top_k_or_top_p_filtering", None)

    orig = getattr(mu.get_next_token_logprobs_from_logits, "_anchored_orig", mu.get_next_token_logprobs_from_logits)
    sig = inspect.signature(orig)

    def patched(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        logits = a["next_token_logits"]
        if isinstance(logits, torch.distributed.tensor.DTensor):
            logits = logits.to_local() if all(p.is_replicate() for p in logits.placements) else None
        sp = a.get("sampling_params")
        filtering = bool(need_top_k_or_top_p_filtering and need_top_k_or_top_p_filtering(sp))
        if (logits is None or a.get("vocab_parallel_group") is not None or a.get("context_parallel_group") is not None
                or (filtering and apply_top_k_top_p is None)):  # fmt: skip
            return orig(*args, **kwargs)
        filt = None
        if filtering:
            top_k, top_p = sp.top_k, sp.top_p

            def filt(x: torch.Tensor) -> torch.Tensor:
                return apply_top_k_top_p(x, top_k=top_k, top_p=top_p)[0]

        return chunked_next_token_logprobs(a["input_ids"], logits, filt=filt)

    patched._anchored_orig = orig
    mu.get_next_token_logprobs_from_logits = patched
    import importlib

    for name in ("nemo_rl.algorithms.loss.loss_input", "nemo_rl.models.automodel.train"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(mod, "get_next_token_logprobs_from_logits"):
            mod.get_next_token_logprobs_from_logits = patched
    return True
