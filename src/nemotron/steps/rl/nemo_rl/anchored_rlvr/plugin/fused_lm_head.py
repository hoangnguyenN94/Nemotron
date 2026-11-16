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

"""Fused output layer + next-token log-probs for the Automodel training loss (logits never materialised).

With long sequences and a ~250k-token vocabulary (Qwen 3.6, Gemma 4), the ``[B, S, V]`` logits and their gradient
take tens of GB per micro-batch, which does not fit next to the model. NeMo-RL v0.8.0 has a fused linear + log-prob
path for the Megatron backend only (``megatron_cfg.use_fused_linear_logprobs``): the model returns next-token
log-probs ``[B, S]`` and ``prepare_loss_input`` uses them as is when ``loss_fn.use_fused_linear_logprobs`` is set.
This module gives the Automodel backend the same contract, for the training loss only:

- ``forward_with_post_processing_fn`` is wrapped: for a ``LossPostProcessor`` whose loss sets
  ``use_fused_linear_logprobs``, the micro-batch's ``input_ids`` and the model's final-logit soft-cap are stashed and
  the soft-cap is switched off in the model (it is applied inside the chunks instead);
- while stashed, the model's ``lm_head`` returns ``logprob[b, t] = log p(input_ids[b, t+1] | h[b, t])`` (last position
  0), computed per chunk of positions as ``linear -> soft-cap -> float32 -> (top-k / top-p mask) -> target logit -
  logsumexp``, each chunk under activation checkpointing (the backward recomputes one chunk at a time).

The numbers are those of the unfused path (``lm_head`` in the head's dtype, then NeMo-RL's float32 log_softmax +
gather). Log-prob inference passes (previous / reference policy, the Stage 1 teacher) keep the ordinary logits.
Temperature must be 1 (NeMo-RL divides the returned tensor by it).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

CHUNK = int(os.environ.get("ANCHORED_FUSED_HEAD_CHUNK", "1024"))
Filter = Callable[[torch.Tensor], torch.Tensor]


class _Ctx:
    input_ids: torch.Tensor | None = None
    softcap: float | None = None
    filt: Filter | None = None
    mask: torch.Tensor | None = None  # [B, S-1] bool: positions whose next token is scored (reply tokens); None = all
    hits: int = 0  # times the head override produced fused log-probs (diagnostic)
    text_config: Any = None  # config whose final_logit_softcapping the model reads after lm_head
    head_desc: str | None = None  # diagnostic: the lm_head module the wrapper patched
    head_obj: Any = None  # diagnostic: last patched head and its model (read by the fallback's one-off print)
    model_obj: Any = None


CTX = _Ctx()


def _chunk_logprobs(h: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, tgt: torch.Tensor,
                    softcap: float | None, filt: Filter | None) -> torch.Tensor:  # fmt: skip
    logits = F.linear(h.to(weight.dtype), weight, bias)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    x = logits.float()
    if filt is not None:
        x = filt(x)
    return x.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(x, dim=-1)


def fused_next_token_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    input_ids: torch.Tensor,
    softcap: float | None = None,
    filt: Filter | None = None,
    chunk: int = CHUNK,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[B, S]`` float32: position ``t`` holds ``log p(input_ids[:, t+1])`` from ``hidden[:, t]``; the last is 0.

    With ``mask`` (``[B, S-1]``, true where the next token is scored), only those positions are projected (prompt
    positions never reach the vocabulary); the others are 0, which the loss and
    the log-prob consumers mask out anyway."""
    from torch.utils.checkpoint import checkpoint

    h, tgt = hidden[:, :-1], input_ids[:, 1:].to(hidden.device)
    grad = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)
    last = torch.zeros(hidden.shape[0], 1, dtype=torch.float32, device=hidden.device)
    if mask is None:
        out = []
        for s in range(0, h.shape[1], chunk):
            args = (h[:, s : s + chunk], weight, bias, tgt[:, s : s + chunk], softcap, filt)
            out.append(checkpoint(_chunk_logprobs, *args, use_reentrant=False) if grad else _chunk_logprobs(*args))
        return torch.cat(out + [last], dim=1) if out else last
    bi, ti = mask.to(hidden.device).bool().nonzero(as_tuple=True)
    hs, ys = h[bi, ti], tgt[bi, ti]  # [N, H], [N]
    pieces = []
    for s in range(0, hs.shape[0], chunk):
        args = (hs[s : s + chunk], weight, bias, ys[s : s + chunk], softcap, filt)
        pieces.append(checkpoint(_chunk_logprobs, *args, use_reentrant=False) if grad else _chunk_logprobs(*args))
    flat = torch.cat(pieces) if pieces else hs.new_zeros(0, dtype=torch.float32)
    dense = torch.zeros(h.shape[0], h.shape[1], dtype=torch.float32, device=hidden.device).index_put((bi, ti), flat)
    return torch.cat([dense, last], dim=1)


def _text_config(model: Any) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    get = getattr(cfg, "get_text_config", None)
    return get() if callable(get) else cfg


def _head(model: Any) -> Any:
    head = getattr(model, "lm_head", None)
    if head is None and callable(getattr(model, "get_output_embeddings", None)):
        head = model.get_output_embeddings()
    return head


def _wrap_head(head: Any) -> None:
    if getattr(head, "_anchored_fused", False):
        return
    plain = head.forward

    def forward(x, *args, **kwargs):
        if CTX.input_ids is None:
            return plain(x, *args, **kwargs)
        if x.dim() != 3:
            raise RuntimeError("fused lm_head expects [B, S, H] hidden states (sequence packing must be off)")
        w = head.weight
        if isinstance(w, torch.distributed.tensor.DTensor):
            w = w.full_tensor()
        b = getattr(head, "bias", None)
        if isinstance(b, torch.distributed.tensor.DTensor):
            b = b.full_tensor()
        # Transformer Engine linears without a bias keep an empty (CPU) placeholder in .bias
        if not isinstance(b, torch.Tensor) or b.numel() != w.shape[0] or getattr(head, "use_bias", True) is False:
            b = None
        elif b.device != w.device:
            b = b.to(w.device)
        CTX.hits += 1
        # the model would soft-cap our [B, S] log-probs after lm_head returns: switch its cap off only now that the
        # override fires (the cap is applied inside the chunks); if the override does not fire, the model keeps
        # capping its full logits as usual, so the fallback path stays exact
        if CTX.softcap is not None and CTX.text_config is not None:
            CTX.text_config.final_logit_softcapping = None
        return fused_next_token_logprobs(x, w, b, CTX.input_ids, CTX.softcap, CTX.filt, mask=CTX.mask)

    head.forward = forward
    head._anchored_fused = True


def _head_state() -> str:
    """Diagnostic: whether the patched head still carries our forward, and what the model's own head attribute is."""
    head, model = CTX.head_obj, CTX.model_obj
    if head is None:
        return "no head recorded"
    own = vars(head).get("forward")
    cur = getattr(model, "lm_head", None) if model is not None else None
    return (f"instance_forward={getattr(own, '__qualname__', own)!s}; class={type(head).__qualname__}; "
            f"model.lm_head_is_patched={cur is head}; model.lm_head={type(cur).__qualname__}@{id(cur):x}; "
            f"training={getattr(model, 'training', None)}")


def _reply_mask(data_dict: Any, input_ids: torch.Tensor) -> torch.Tensor | None:
    """``[B, S-1]`` bool, true where the next token is a reply token (``token_mask``); None if not available."""
    tm = data_dict.get("token_mask") if hasattr(data_dict, "get") else None
    if tm is None or tm.dim() != 2 or tm.shape[0] != input_ids.shape[0]:
        return None
    S = input_ids.shape[1]
    tm = tm[:, :S]
    if tm.shape[1] < S:
        return None
    return tm[:, 1:].to(input_ids.device).bool()


def _mtp_modules(model: Any) -> list[Any]:
    out = []
    for m in (model, getattr(model, "model", None)):
        mtp = getattr(m, "mtp", None) if m is not None else None
        if mtp is not None and not any(mtp is x for x in out):
            out.append(mtp)
    return out


def install() -> bool:
    """Wrap NeMo-RL's Automodel ``forward_with_post_processing_fn`` (worker side). Idempotent.

    - training loss (``LossPostProcessor`` whose loss sets ``use_fused_linear_logprobs``) and log-prob passes
      (``LogprobsPostProcessor``: previous / reference policy, Stage 1 teacher) get the fused head;
    - only reply positions (``token_mask``) are projected (``ANCHORED_FUSED_REPLY_ONLY``, default on);
    - the model's MTP head is skipped in training forwards (its output is not part of our loss;
      ``ANCHORED_SKIP_MTP``, default on)."""
    if os.environ.get("ANCHORED_FUSED_LM_HEAD", "1") == "0":
        return False
    try:
        import nemo_rl.models.automodel.train as at
    except ImportError:  # NeMo-RL absent or stubbed (unit tests, data prep)
        return False
    if getattr(at.forward_with_post_processing_fn, "_anchored_fused", False):
        return True
    try:
        from nemo_rl.algorithms.logits_sampling_utils import apply_top_k_top_p, need_top_k_or_top_p_filtering
    except ImportError:
        apply_top_k_top_p = need_top_k_or_top_p_filtering = None
    reply_only = os.environ.get("ANCHORED_FUSED_REPLY_ONLY", "1") != "0"
    skip_mtp = os.environ.get("ANCHORED_SKIP_MTP", "1") != "0"
    release_cache = os.environ.get("ANCHORED_LOGPROB_EMPTY_CACHE", "1") != "0"
    orig = at.forward_with_post_processing_fn

    # LogprobsPostProcessor turns logits into next-token log-probs itself; given the fused [B, S] output (position t
    # = log p(token t+1)), pass it through (it then prepends 0 and masks padding as usual)
    lpp = at.LogprobsPostProcessor
    if not getattr(lpp._compute_local_logprobs, "_anchored_fused", False):
        plain_local = lpp._compute_local_logprobs

        def compute_local(self, logits, input_ids):
            if logits.dim() == 2:
                return logits[:, : input_ids.shape[1] - 1].float()
            # full [B, S, V] logits reached the post-processor (the head override did not fire for this model path):
            # same values as NeMo-RL's log_softmax + gather, computed per chunk of positions (no float32 copy of the
            # whole tensor, which can exceed the free memory for large vocabularies)
            if not getattr(compute_local, "_warned", False):
                # wrapper_active False = NeMo-RL called the unwrapped forward_with_post_processing_fn; True = the wrapper
                # ran but the model's head call bypassed the wrapped lm_head (different module / forward path)
                print(f"[fused_lm_head] log-prob pass got full logits {tuple(logits.shape)}: chunked fallback "
                      f"(head override hits so far: {CTX.hits}; wrapper_active={CTX.input_ids is not None}; "
                      f"wrapped_head={CTX.head_desc}; {_head_state()})", flush=True)
                compute_local._warned = True
            sp = getattr(self, "sampling_params", None)
            filt = None
            if sp is not None and need_top_k_or_top_p_filtering and need_top_k_or_top_p_filtering(sp):
                top_k, top_p = sp.top_k, sp.top_p

                def filt(x):
                    return apply_top_k_top_p(x, top_k=top_k, top_p=top_p)[0]

            S1 = input_ids.shape[1] - 1
            if S1 <= 0:
                return logits.new_zeros((input_ids.shape[0], 0), dtype=torch.float32)
            tgt = input_ids[:, 1:].to(logits.device)
            out = []
            with torch.no_grad():
                for s in range(0, S1, CHUNK):
                    x = logits[:, s : min(s + CHUNK, S1)].float()
                    if filt is not None:
                        x = filt(x)
                    out.append(x.gather(-1, tgt[:, s : s + x.shape[1]].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(x, dim=-1))
            return torch.cat(out, dim=1)

        compute_local._anchored_fused = True
        lpp._compute_local_logprobs = compute_local

    def wrapped(model, prepared, post_processing_fn, processed_mb, *args, **kwargs):
        loss_fn = getattr(post_processing_fn, "loss_fn", None)
        is_loss = isinstance(post_processing_fn, at.LossPostProcessor) and getattr(loss_fn, "use_fused_linear_logprobs", False)
        is_lp = isinstance(post_processing_fn, at.LogprobsPostProcessor) and not getattr(post_processing_fn, "enable_seq_packing", False)
        if not (is_loss or is_lp):
            return orig(model, prepared, post_processing_fn, processed_mb, *args, **kwargs)
        sp = kwargs.get("sampling_params", args[2] if len(args) > 2 else None)
        if sp is not None and float(getattr(sp, "temperature", 1.0) or 1.0) != 1.0:
            raise RuntimeError("fused lm_head log-probs assume temperature 1.0")
        filt = None
        if sp is not None and need_top_k_or_top_p_filtering and need_top_k_or_top_p_filtering(sp):
            top_k, top_p = sp.top_k, sp.top_p

            def filt(x: torch.Tensor) -> torch.Tensor:
                return apply_top_k_top_p(x, top_k=top_k, top_p=top_p)[0]

        head = _head(model)
        if head is None:
            raise RuntimeError("fused lm_head: model has no lm_head")
        _wrap_head(head)
        if CTX.head_desc is None:
            CTX.head_desc = f"{type(model).__name__}.lm_head:{type(head).__name__}@{id(head):x}"
        CTX.head_obj, CTX.model_obj = head, model
        tc = _text_config(model)
        cap = getattr(tc, "final_logit_softcapping", None) if tc is not None else None
        ids = prepared.model_batch["input_ids"]
        CTX.input_ids, CTX.softcap, CTX.filt, CTX.text_config = ids, cap, filt, tc
        CTX.mask = _reply_mask(processed_mb.data_dict, ids) if reply_only else None
        mtps = _mtp_modules(model) if (skip_mtp and is_loss and getattr(model, "training", False)) else []
        saved = [m.forward for m in mtps]
        for m in mtps:
            m.forward = lambda *a, **k: None  # MTP output is not part of our loss
        if is_lp and release_cache and torch.cuda.is_available():
            # FSDP's float32 output cast of the full logits needs one large block, which a fragmented caching allocator
            # may fail to provide even with enough reserved memory. Hand the cache back before each no-grad log-prob
            # forward so the block can be allocated fresh; values are unchanged.
            torch.cuda.empty_cache()
        try:
            return orig(model, prepared, post_processing_fn, processed_mb, *args, **kwargs)
        finally:
            CTX.input_ids = CTX.softcap = CTX.filt = CTX.mask = CTX.text_config = None
            if cap is not None:
                tc.final_logit_softcapping = cap
            for m, f in zip(mtps, saved):
                m.forward = f

    wrapped._anchored_fused = True
    at.forward_with_post_processing_fn = wrapped
    # the policy worker imports the function by name (get_logprobs / reference / teacher passes): patch its reference
    # too, or those passes keep NeMo-RL's full-logits path
    import importlib

    for name in ("nemo_rl.models.policy.workers.automodel_policy_worker",):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(mod, "forward_with_post_processing_fn"):
            mod.forward_with_post_processing_fn = wrapped
    return True
