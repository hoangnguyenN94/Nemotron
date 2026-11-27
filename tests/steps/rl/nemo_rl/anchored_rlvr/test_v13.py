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

"""v13: thinking budgets by difficulty, thinking always ON, correctness first."""

from __future__ import annotations

import pytest

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import advantage as adv
from tests.steps.rl.nemo_rl.anchored_rlvr.test_v11 import CALL, MSG, TOOL_TEXT, _run

CFG = {"budget": {"tool": [30, 160], "msg": [80, 400], "alpha": 1.0, "min_think": 4, "lam": 0.5}}


def test_budget_tracks_difficulty() -> None:
    assert adv.think_budget(1.0, 30, 160) == 30
    assert adv.think_budget(0.0, 30, 160) == 160
    assert adv.think_budget(0.5, 80, 400) == pytest.approx(240)


def test_budget_scores() -> None:
    s, used = adv.budget_scores([20, 300, 0, 500], [True, True, True, False], [False, False, False, False],
                                [1.0, 1.0, 1.0, 0.8], [0, 0, 0, 0.5], [1, 1, 1, 1], CFG["budget"])  # fmt: skip
    assert s[0] == 1.0  # within the easy-step budget
    assert s[1] == pytest.approx(30 / 300)  # far over it
    assert s[2] == 0.0  # thinking skipped: never rewarded (stays in the thinking mode)
    assert s[3] == pytest.approx(0.8 * 0.5)  # reasoning row: the Stage 2 term
    assert used[3] == 0.0


def test_v13_estimator_prefers_short_correct_thinking_and_never_a_skip() -> None:
    wrong = TOOL_TEXT.replace("get_order", "cancel_order")
    specs = [(25, TOOL_TEXT, None)] * 3 + [(300, TOOL_TEXT, None)] * 3 + [(25, wrong, None), (0, TOOL_TEXT, "free")]
    a, _ = _run(CFG, specs, CALL, [1.0] * 6 + [0.0, 1.0])
    assert (a[:3] > a[3]).all()  # short correct beats long correct
    assert (a[3:6] > a[6]).all()  # long correct still beats wrong
    assert a[7] < a[0]  # a correct skip is not rewarded like short thinking
    assert adv.STEP_METRICS["anchored/b13_skip_agent"] == pytest.approx(1 / 8)


def test_v13_message_budget_is_wider() -> None:
    specs = [(70, "Your order ships today.", None)] * 4 + [(390, "Your order ships today.", None)] * 4
    a, _ = _run(CFG, specs, MSG, [1.0] * 8, pre_tool=None)
    assert (a[:4] > a[4:]).all()


def test_trace_budget() -> None:
    cfg = {"tool": [20, 160], "msg": [60, 400], "g_tighten": 0.5, "min_think": 4}
    s, used = adv.budget_scores([50, 50, 50], [True, True, True], [False, False, True], [1.0, 0.0, 1.0],
                                [0, 0, 0], [1, 1, 1], cfg, [100, 100, 300])  # fmt: skip
    assert used == [50.0, 100.0, 150.0]  # own shortest trace, halved where solved without thinking
    assert s == [1.0, 1.0, 1.0]
    _, used = adv.budget_scores([50], [True], [False], [1.0], [0], [1], cfg, [10])
    assert used == [20.0]  # clamped to the floor
