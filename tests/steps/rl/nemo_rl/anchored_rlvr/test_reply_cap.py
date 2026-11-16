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

"""Stage-2 reply cap: the environment marks the reply turn, the vLLM worker caps it and hides the mark."""

from __future__ import annotations

from pathlib import Path

import yaml

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.env import next_stop_strings, step_one
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap import MARKER_PREFIX, apply_reply_cap, reply_cap_marker

CONFIG = Path(__file__).resolve().parents[5] / "src/nemotron/steps/rl/nemo_rl/anchored_rlvr/config"


def test_marker_caps_and_is_removed() -> None:
    stops, n = apply_reply_cap([reply_cap_marker(1024), "</s>"], 6144, 6144)
    assert stops == ["</s>"] and n == 1024
    stops, n = apply_reply_cap([reply_cap_marker(1024)], 6144, 6144)
    assert stops is None and n == 1024  # vLLM gets no stop strings, not an empty list
    assert all(not s.startswith(MARKER_PREFIX) for s in (apply_reply_cap([reply_cap_marker(9), "x"], 50, 50)[0] or []))


def test_cap_never_raises_the_budget() -> None:
    assert apply_reply_cap([reply_cap_marker(1024)], 300, 6144)[1] == 300  # context / speculative clamps win
    assert apply_reply_cap([reply_cap_marker(1024)], None, 6144)[1] == 1024
    assert apply_reply_cap([reply_cap_marker(1024)], 0, 6144)[1] == 1


def test_untouched_without_marker() -> None:
    assert apply_reply_cap(["</s>"], 6144, 6144) == (["</s>"], 6144)
    assert apply_reply_cap(None, 6144, 6144) == (None, 6144)


def test_env_marks_only_continuing_rollouts() -> None:
    assert next_stop_strings(["", "</think>", None], 1024) == [[reply_cap_marker(1024)]] * 2 + [None]
    assert next_stop_strings(["", None], None) == [None, None]


def test_thinking_turn_continues_and_reply_turn_ends() -> None:
    row = {"label": "12", "domain": "math"}
    kw = {"thinking": True, "close_text": "</think>", "eot_text": "<|im_end|>"}
    turn1 = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "think</think>"}]
    assert step_one(turn1, row, **kw)[1] == ""  # closed on its own: the reply follows (marked)
    capped = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "think..."}]
    assert step_one(capped, row, **kw)[1] == "</think>"  # thinking cap: forced close, then the reply (marked)
    done = turn1 + [{"role": "environment", "content": ""}, {"role": "assistant", "content": "12<|im_end|>"}]
    assert step_one(done, row, **kw)[1] is None


def test_stage2_configs_share_reply_cap_and_limits() -> None:
    caps, limits = set(), set()
    for m in ("n35", "qwen36", "gemma4"):
        cfg = yaml.safe_load((CONFIG / f"{m}_stage2.yaml").read_text())
        caps.add(cfg["anchored"]["reply_cap"])
        limits.add((cfg["policy"]["max_total_sequence_length"], cfg["policy"]["generation"]["max_new_tokens"]))
    assert caps == {1024}
    assert len(limits) == 1
