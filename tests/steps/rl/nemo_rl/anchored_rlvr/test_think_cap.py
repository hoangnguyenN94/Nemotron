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

"""v8.1 (opt-in ``anchored.think_cap_msg``): a random share of message-row rollouts get a short thinking cap."""

from __future__ import annotations

import json

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.processor import first_turn_stop_strings
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap import (
    THINK_MARKER_PREFIX,
    apply_reply_cap,
    apply_think_cap,
    has_think_marker,
    reply_cap_marker,
    think_cap_marker,
)

MSG = "toolcall:" + json.dumps([{"type": "message", "content": "hi"}])
TOOL = "toolcall:" + json.dumps([{"type": "function", "name": "f", "arguments": {}}])
CAP = {"cap": 128, "frac": 0.25}


def test_draw_under_frac_caps_and_hides_the_marker() -> None:
    stops, n = apply_think_cap([think_cap_marker(128, 0.25)], 6144, 6144, draw=0.1)
    assert stops is None and n == 128


def test_draw_over_frac_keeps_the_budget() -> None:
    stops, n = apply_think_cap([think_cap_marker(128, 0.25), "x"], 6144, 6144, draw=0.9)
    assert stops == ["x"] and n == 6144


def test_never_raises_the_budget_and_ignores_other_stops() -> None:
    assert apply_think_cap([think_cap_marker(128, 1.0)], 64, 6144, draw=0.0)[1] == 64
    assert apply_think_cap(["x"], 6144, 6144, draw=0.0) == (["x"], 6144)
    assert apply_think_cap(None, 6144, 6144) == (None, 6144)


def test_reply_and_think_markers_do_not_interfere() -> None:
    # the reply turn carries only the reply marker; the think helper leaves it alone and vice versa
    assert apply_think_cap([reply_cap_marker(1024)], 6144, 6144, draw=0.0) == ([reply_cap_marker(1024)], 6144)
    assert apply_reply_cap([think_cap_marker(128, 1.0)], 6144, 6144) == ([think_cap_marker(128, 1.0)], 6144)


def test_processor_marks_only_stage2_message_rows_when_enabled() -> None:
    (mark,) = first_turn_stop_strings(MSG, stage=2, think_cap=CAP)
    assert mark.startswith(THINK_MARKER_PREFIX)
    assert first_turn_stop_strings(TOOL, stage=2, think_cap=CAP) is None
    assert first_turn_stop_strings("math:42", stage=2, think_cap=CAP) is None
    assert first_turn_stop_strings(MSG, stage=1, think_cap=CAP) is None
    assert first_turn_stop_strings(MSG, stage=2, think_cap=None) is None  # off by default: stock behaviour


def test_think_marker_detection_drives_the_truncation_override() -> None:
    # the worker keeps a cap-cut first turn alive (no "truncated") only when the request carried the sentinel
    assert has_think_marker([think_cap_marker(192, 0.25)])
    assert not has_think_marker([reply_cap_marker(1024)])
    assert not has_think_marker(None) and not has_think_marker([])
