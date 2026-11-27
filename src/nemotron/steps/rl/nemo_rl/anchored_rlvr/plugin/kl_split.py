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

"""Per-row KL coefficient ("split KL").

``anchored.kl_split`` maps a row kind to its KL coefficient, e.g. ``{default: 0.02, tool: 0.05}``: tool-call rows
(label ``toolcall:...``) are held closer to the base model than the other rows. Opt-in ``msg`` gives the message steps
among them (the agent speaking, ``{"type": "message"}``) their own coefficient; without it they take ``tool``. Keys
other than ``default``, ``tool`` and ``msg`` match the row's domain family (the part of ``domain`` before the first
``/``).

NeMo-RL's ``ClippedPGLossFn`` multiplies the k3 KL by one scalar, ``loss_fn.reference_policy_kl_penalty``. The runner
sets that scalar to ``kl_split.default`` and stores each rollout's ratio ``coef / default`` in
``train_data["kl_scale"]``; ``SplitKLLossFn`` multiplies the per-token KL by that ratio before NeMo-RL reduces it.
Everything else in the loss is unchanged, and without ``kl_scale`` in the batch the loss is NeMo-RL's own.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

TOOL_KEY = "tool"
MSG_KEY = "msg"
TOOLCALL_PREFIX = "toolcall:"


def is_message_label(label: Any) -> bool:
    """True for a next-action row whose expected action is a message to the user (the agent speaking)."""
    text = str(label or "")
    if not text.startswith(TOOLCALL_PREFIX):
        return False
    try:
        expected = json.loads(text[len(TOOLCALL_PREFIX) :])
    except ValueError:
        return False
    first = expected[0] if isinstance(expected, list) and expected else expected
    return isinstance(first, dict) and first.get("type") == "message"


def check_kl_split(split: dict[str, Any]) -> list[str]:
    """Problems with a ``kl_split`` block (empty when it is usable)."""
    if not isinstance(split, dict) or "default" not in split:
        return ["anchored.kl_split needs a 'default' coefficient"]
    problems = []
    for key, value in split.items():
        try:
            ok = float(value) >= 0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            problems.append(f"anchored.kl_split.{key} must be a number >= 0, got {value!r}")
    if not problems and float(split["default"]) <= 0:
        problems.append("anchored.kl_split.default must be > 0 (it is the loss's base KL coefficient)")
    return problems


def row_kl_coef(split: dict[str, Any], label: Any, domain: Any) -> float:
    """One row's KL coefficient: ``msg`` for message steps (when set), ``tool`` for tool-call rows, else its domain
    family, else ``default``."""
    if MSG_KEY in split and is_message_label(label):
        return float(split[MSG_KEY])
    if TOOL_KEY in split and str(label or "").startswith(TOOLCALL_PREFIX):
        return float(split[TOOL_KEY])
    family = str(domain or "").split("/")[0]
    if family and family not in (TOOL_KEY, MSG_KEY) and family in split and family != "default":
        return float(split[family])
    return float(split["default"])


def kl_scales(split: dict[str, Any], infos: Iterable[dict[str, Any]]) -> list[float]:
    """Per rollout, its coefficient divided by ``default`` (the factor applied to NeMo-RL's per-token KL)."""
    base = float(split["default"])
    return [row_kl_coef(split, (i or {}).get("label"), (i or {}).get("domain")) / base for i in infos]


def nothink_is_fix(data: Any) -> Any:
    """v11 adaptive no-think: the forced think close of a rollout flagged in ``data["nt_forced"]`` (its first trained
    token) was appended by the vLLM worker with behaviour log-prob 0, so NeMo-RL's token importance weight
    ``exp(prev - generation)`` equals the policy's own (tiny) probability of that token and the decision to skip the
    thinking would get almost no gradient. Its generation log-prob is set to ``prev_logprobs`` (weight 1): a correct
    forced no-think reply then pushes the close up at full strength (failed ones carry no negative advantage). Returns
    ``data`` unchanged when nothing is flagged, else a shallow copy with a new ``generation_logprobs``."""
    flags = None if data is None else data.get("nt_forced")
    if flags is None or not bool((flags > 0).any()):
        return data
    import copy

    import torch

    mask = data["token_mask"]
    gen = data["generation_logprobs"].clone()
    prev = data["prev_logprobs"]
    rows = torch.nonzero(flags.to(mask.device) > 0).flatten().tolist()
    for r in rows:
        pos = torch.nonzero(mask[r] > 0).flatten()
        if len(pos):
            p = int(pos[0])
            gen[r, p] = prev[r, p].to(gen.dtype)
    out = copy.copy(data)
    out["generation_logprobs"] = gen
    return out


def _make_loss_class():
    from nemo_rl.algorithms.loss import loss_functions as lf

    class SplitKLLossFn(lf.ClippedPGLossFn):
        """NeMo-RL's clipped PG loss with the per-token KL scaled per rollout by ``data["kl_scale"]``."""

        def __call__(self, next_token_logprobs=None, data=None, *args, **kwargs):
            data = nothink_is_fix(data)  # v11: importance weight 1 on forced think closes (no-op otherwise)
            scale = None if data is None else data.get("kl_scale")
            if scale is None or not self.reference_policy_kl_penalty:
                return super().__call__(next_token_logprobs, data, *args, **kwargs)
            original = lf.calculate_kl

            def scaled_kl(*a, **k):
                out = original(*a, **k)
                # only the regularisation term passes importance_sampling_weights; the gen / policy KL diagnostics
                # do not, and stay unscaled
                if k.get("importance_sampling_weights") is None:
                    return out
                return out * scale.to(device=out.device, dtype=out.dtype).reshape(-1, *([1] * (out.dim() - 1)))

            lf.calculate_kl = scaled_kl
            try:
                return super().__call__(next_token_logprobs, data, *args, **kwargs)
            finally:
                lf.calculate_kl = original

    return SplitKLLossFn


try:  # importable by dotted name on the policy workers (the loss object is sent to them)
    SplitKLLossFn = _make_loss_class()
except ImportError:  # NeMo-RL absent (unit tests of the helpers)
    SplitKLLossFn = None
