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

"""v14: reply budget inside the correctness bonus, duplicate-call rule, reasoning rows correctness-only."""

from __future__ import annotations

import json

import pytest
import torch

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import advantage as adv
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import toolcall
from tests.steps.rl.nemo_rl.anchored_rlvr.test_v11 import (
    CALL, CLOSE, CLOSE_ID, EOT, G, SIGNALS, TOOL_TEXT, _rollout,
)  # fmt: skip

BUDGET = {"tool": [20, 160], "msg": [60, 400], "g_tighten": 0.5, "min_think": 4, "lam": 0.5, "reason_speed": 0.0}
V14 = {"budget": BUDGET, "reply_len": {"bonus": True, "words": 35, "cover": 0.75, "lam": 0.5}, "dup_call": True}
FACTS = "toolcall:" + json.dumps({"type": "message", "content": "Order A1 ships on 2026-11-25 to 42 Main Street."})


def _est(specs, labels, correct, infos_extra=None):
    prompt = torch.arange(5)
    logs = [_rollout(prompt, think=t, reply=r, nothink=None) for t, r in specs]
    infos = [{"label": lab, "L_off": 20.0, "g": 0.75, "pre_tool": None} for lab in labels]
    for i, extra in enumerate(infos_extra or []):
        infos[i].update(extra)
    gen = [len(adv.generated_ids(m)) for m in logs]
    mask = torch.zeros(len(gen), 5 + max(gen))
    for i, x in enumerate(gen):
        mask[i, 5 : 5 + x] = 1
    est = adv.GatedGDPOEstimator(G, close_id=CLOSE_ID, agent_signals=SIGNALS, close_text=CLOSE, eot_text=EOT, v11=V14)
    out = est.compute_advantage(torch.stack([m[0]["token_ids"] for m in logs]), torch.tensor(correct), mask,
                                {"message_log": logs, "extra_env_info": infos})  # fmt: skip
    return out[:, 0]


def test_reasoning_rows_get_no_length_term() -> None:
    s, _ = adv.budget_scores([500, 50], [False, False], [False, False], [0.8, 0.8], [0.2, 1.0], [1, 1], BUDGET)
    assert s == [0.0, 0.0]
    s13, _ = adv.budget_scores([500], [False], [False], [0.8], [0.5], [1], {**BUDGET, "reason_speed": 1.0})
    assert s13 == [pytest.approx(0.4)]


def test_duplicate_call_detection() -> None:
    prior = toolcall.prior_call_keys([{"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "A1"}'}}]}])  # fmt: skip
    other = 'toolcall:' + json.dumps({"type": "function_call", "name": "get_user", "arguments": {"user_id": "u1"}})
    assert toolcall.duplicate_call(other, TOOL_TEXT, prior)  # repeats get_order(A1) instead of the expected call
    assert not toolcall.duplicate_call(CALL, TOOL_TEXT, prior)  # the expected action itself is never a "duplicate"
    assert not toolcall.duplicate_call(other, TOOL_TEXT, [])
    assert not toolcall.duplicate_call(other, "no call here", prior)


def test_duplicate_call_scores_zero() -> None:
    prior = toolcall.prior_call_keys([{"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "get_order", "arguments": {"order_id": "A1"}}}]}])  # fmt: skip
    label = 'toolcall:' + json.dumps({"type": "function_call", "name": "get_order", "arguments": {"order_id": "B2"}})
    good = TOOL_TEXT.replace("A1", "B2")
    specs = [(30, good)] * 4 + [(30, TOOL_TEXT)] * 4  # 4 right, 4 repeat the earlier call (partial credit otherwise)
    a = _est(specs, [label] * 8, [1.0] * 4 + [0.0] * 4, [{"prior_calls": prior}] * 8)
    assert (a[:4] > 0).all() and (a[4:] < 0).all()
    assert adv.STEP_METRICS["anchored/b14_dup_call"] == pytest.approx(0.5)


def test_short_reply_wins_only_when_facts_are_kept() -> None:
    long_full = "Sure thing, I just looked it up for you and I can confirm that your order A1 is going to ship out " \
        "on 2026-11-25 and it will be delivered to 42 Main Street, which is the address we have on file for you " \
        "today, so there is nothing else you need to do right now."  # fmt: skip
    short_full = "Order A1 ships 2026-11-25 to 42 Main Street."
    short_thin = "It ships soon."
    specs = [(80, long_full)] * 3 + [(80, short_full)] * 3 + [(80, short_thin)] * 2
    a = _est(specs, [FACTS] * 8, [1.0] * 8)
    assert (a[3:6] > a[0]).all()  # same facts, shorter: higher
    assert (a[0:3] > a[6]).all()  # dropping the facts never pays


def test_v15_per_row_reply_target() -> None:
    r = adv.reply_len_rewards(["a " * 80, "a " * 80, "a " * 30], [True, True, True], [1, 1, 1], [40, 60, 40])
    assert r == [pytest.approx(0.5), pytest.approx(0.75), 1.0]
    assert adv.reply_len_rewards(["a " * 80], [True], [1], 40) == [pytest.approx(0.5)]  # scalar target still works


def test_v15_voice_rows_get_the_voice_budget() -> None:
    v = {**V14, "reply_len": {"bonus": True, "words": 60, "words_voice": 20, "cover": 0.75, "lam": 0.5}}
    reply = ("Order A1 ships 2026-11-25 to 42 Main Street, and that is the address we have on file for you today, "
             "so you do not need to change anything at all right now.")  # ~30 words
    prompt = torch.arange(5)
    logs = [_rollout(prompt, think=60, reply=reply, nothink=None) for _ in range(8)]
    for voice in (True, False):
        infos = [{"label": FACTS, "L_off": 20.0, "g": 0.75, "pre_tool": voice} for _ in logs]
        gen = [len(adv.generated_ids(m)) for m in logs]
        mask = torch.zeros(len(gen), 5 + max(gen))
        for i, x in enumerate(gen):
            mask[i, 5 : 5 + x] = 1
        est = adv.GatedGDPOEstimator(G, close_id=CLOSE_ID, agent_signals=SIGNALS, close_text=CLOSE, eot_text=EOT, v11=v)
        est.compute_advantage(torch.stack([m[0]["token_ids"] for m in logs]), torch.tensor([1.0] * 8), mask,
                              {"message_log": logs, "extra_env_info": infos})  # fmt: skip
        mean_r = adv.STEP_METRICS["anchored/reward_mean"]
        if voice:
            r_voice = mean_r
        else:
            assert mean_r > r_voice  # the same 20-word reply is over the voice budget (20) but within the text one (60)


def test_v15_natural_lead_in_rewards() -> None:
    call = TOOL_TEXT
    lead = "Sure, pulling up order A1 for you now.\n" + call
    earlier = ["Sure, pulling up order A1 for you now."]
    # first call of a turn, instructed: a lead-in pays, silence does not
    assert adv.pre_tool_rewards([lead, call], [True, True], [True, True], [1, 1], 20, [True, True], [[], []]) == [1.0, 0.0]
    # chained call (after a tool result): silence pays, a lead-in does not
    assert adv.pre_tool_rewards([lead, call], [True, True], [True, True], [1, 1], 20, [False, False], [[], []]) == [0.0, 1.0]
    # an echo of an earlier line does not pay
    assert adv.pre_tool_rewards([lead], [True], [True], [1], 20, [True], [earlier]) == [0.0]
    # plain rows (no instruction): no text before calls, as before
    assert adv.pre_tool_rewards([lead, call], [True, True], [False, False], [1, 1], 20, [True, True], [[], []]) == [0.0, 1.0]
    # without the v15 arguments the v11 behaviour is unchanged
    assert adv.pre_tool_rewards([lead, call], [True, True], [True, True], [1, 1], 20) == [1.0, 0.0]
    assert adv.echoes("Pulling up order A1 now", ["Sure, pulling up order A1 for you now."]) and not adv.echoes("Booking it", ["Hi"])
