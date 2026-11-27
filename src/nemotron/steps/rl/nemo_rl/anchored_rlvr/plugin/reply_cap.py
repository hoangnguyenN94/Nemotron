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

"""Stage 2 reply-cap sentinel (pure helpers, no NeMo-RL / vLLM imports): the environment marks the reply turn, and
``reply_cap_worker`` reads and removes the mark before vLLM sees it."""

from __future__ import annotations

from typing import Any

MARKER_PREFIX = "\x00anchored_reply_cap:"


def reply_cap_marker(cap: int) -> str:
    """The sentinel stop string the environment returns for the reply turn (never occurs in generated text)."""
    return f"{MARKER_PREFIX}{int(cap)}"


def apply_reply_cap(stop_strings: Any, max_new_tokens: int | None, default_max: int) -> tuple[Any, int | None]:
    """(stop strings without the sentinel, capped max_new_tokens). ``default_max`` stands in for a None budget."""
    if not stop_strings:
        return stop_strings, max_new_tokens
    caps = [int(s[len(MARKER_PREFIX) :]) for s in stop_strings if isinstance(s, str) and s.startswith(MARKER_PREFIX)]
    if not caps:
        return stop_strings, max_new_tokens
    kept = [s for s in stop_strings if not (isinstance(s, str) and s.startswith(MARKER_PREFIX))]
    budget = default_max if max_new_tokens is None else max_new_tokens
    return (kept or None), max(1, min(budget, min(caps)))


# Opt-in (anchored.think_cap_msg, v8.1): a share of the rollouts of message rows (the agent speaking) get a short
# thinking cap in turn 1, so GDPO sees short-thinking replies to rank. The processor puts the sentinel in the row's
# first-turn stop strings; the vLLM worker draws per request whether to apply it.
THINK_MARKER_PREFIX = "\x00anchored_think_cap:"


def think_cap_marker(cap: int, frac: float) -> str:
    """The first-turn sentinel: cap the thinking at ``cap`` tokens with probability ``frac`` per rollout."""
    return f"{THINK_MARKER_PREFIX}{int(cap)}:{float(frac)}"


def has_think_marker(stop_strings: Any) -> bool:
    """True when a request's stop strings carry the think-cap sentinel (a v8.1 message-row first turn)."""
    return bool(stop_strings) and any(isinstance(s, str) and s.startswith(THINK_MARKER_PREFIX) for s in stop_strings)


def apply_think_cap(
    stop_strings: Any, max_new_tokens: int | None, default_max: int, draw: float | None = None
) -> tuple[Any, int | None]:
    """(stop strings without the think sentinel, max_new_tokens capped when the draw falls under ``frac``)."""
    if not stop_strings:
        return stop_strings, max_new_tokens
    marks = [s for s in stop_strings if isinstance(s, str) and s.startswith(THINK_MARKER_PREFIX)]
    if not marks:
        return stop_strings, max_new_tokens
    kept = [s for s in stop_strings if not (isinstance(s, str) and s.startswith(THINK_MARKER_PREFIX))]
    cap_s, frac_s = marks[0][len(THINK_MARKER_PREFIX) :].split(":")
    if draw is None:
        import random

        draw = random.random()
    if draw >= float(frac_s):
        return (kept or None), max_new_tokens
    budget = default_max if max_new_tokens is None else max_new_tokens
    return (kept or None), max(1, min(budget, int(cap_s)))


# v11 (opt-in, anchored.v11.nothink): adaptive no-think. A share of first turns get the think close appended to the
# prompt by the vLLM worker and reported as the first *generated* token (behaviour log-prob 0), so the close is a
# trained token: a correct no-think reply raises the policy's own probability of closing at once (AdaptThink-style
# importance sampling; TIS / PPO clip handle the off-policy token). The reply is capped at ``cap`` tokens.
NOTHINK_MARKER_PREFIX = "\x00anchored_nothink:"


def nothink_marker(p: float, close_id: int, cap: int, p_think: float = 0.0, min_think: int = 8) -> str:
    """First-turn sentinel: with probability ``p`` per rollout, force the close (token ``close_id``), reply <= ``cap``;
    with probability ``p_think`` (v11f) force thinking instead: the close cannot come in the first ``min_think`` tokens
    (vLLM ``min_tokens`` holds back stop tokens), so every group keeps thinking rollouts to compare against."""
    return f"{NOTHINK_MARKER_PREFIX}{float(p)}:{int(close_id)}:{int(cap)}:{float(p_think)}:{int(min_think)}"


MINTHINK_MARKER_PREFIX = "\x00anchored_minthink:"


def apply_min_think(stop_strings: Any) -> tuple[Any, int | None]:
    """(stop strings without the forced-think sentinel, its min_tokens or None)."""
    if not stop_strings:
        return stop_strings, None
    marks = [s for s in stop_strings if isinstance(s, str) and s.startswith(MINTHINK_MARKER_PREFIX)]
    if not marks:
        return stop_strings, None
    kept = [s for s in stop_strings if not (isinstance(s, str) and s.startswith(MINTHINK_MARKER_PREFIX))]
    return (kept or None), int(marks[0][len(MINTHINK_MARKER_PREFIX):])


def apply_nothink(stop_strings: Any, draw: float | None = None) -> tuple[Any, tuple[int, int] | None]:
    """(stop strings without the sentinel, (close_id, cap) when this rollout is forced to skip thinking, else None).
    When the draw lands in the forced-think band (v11f), the forced-think sentinel replaces it in the stop strings."""
    if not stop_strings:
        return stop_strings, None
    marks = [s for s in stop_strings if isinstance(s, str) and s.startswith(NOTHINK_MARKER_PREFIX)]
    if not marks:
        return stop_strings, None
    kept = [s for s in stop_strings if not (isinstance(s, str) and s.startswith(NOTHINK_MARKER_PREFIX))]
    parts = marks[0][len(NOTHINK_MARKER_PREFIX) :].split(":")
    p_s, close_s, cap_s = parts[:3]
    p_think, min_think = (float(parts[3]), int(parts[4])) if len(parts) >= 5 else (0.0, 0)
    if draw is None:
        import random

        draw = random.random()
    if draw < float(p_s):
        return (kept or None), (int(close_s), int(cap_s))
    if p_think > 0 and draw < float(p_s) + p_think and min_think > 0:
        return (kept or []) + [f"{MINTHINK_MARKER_PREFIX}{min_think}"], None
    return (kept or None), None
