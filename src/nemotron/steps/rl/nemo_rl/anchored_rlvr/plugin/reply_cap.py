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
