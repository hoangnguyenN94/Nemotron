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

"""Stage-2 agent signals equal the reference implementation's rewards (``agent_signals``) and its GDPO advantages."""

from __future__ import annotations

import json
import math
import random
from types import SimpleNamespace

import pytest
import torch

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import advantage as adv
from tests.steps.rl.nemo_rl.anchored_rlvr.reference import (
    RECIPES,
    TRAIN_PY,
    load_by_path,
    needs_reference,
    reference_function,
    reference_objectives,
)

pytestmark = needs_reference
G = 8
TOL = 1e-5
SIGNALS = {"think_only": True, "partial": True, "msg_cover": 0.5, "write_speed": 0.0}  # the Stage 2 configs' values
CLOSE, EOT = "</think>", "<|im_end|>"
CLOSE_ID = 7


def _call(name: str, **args) -> dict:
    return {"type": "function_call", "name": name, "arguments": json.dumps(args)}


def _label(*actions: dict) -> str:
    return "toolcall:" + json.dumps(actions[0] if len(actions) == 1 else list(actions))


# (label, candidate replies): a look-up, a state change, a message with facts, a message with none, a plain row
PROMPTS = [
    (_label(_call("get_order", order_id="A1")),
     ['{"name": "get_order", "arguments": {"order_id": "A1"}}', '{"name": "get_order", "arguments": {"order_id": "B2"}}',
      "I will check that.", '{"name": "cancel_order", "arguments": {"order_id": "A1"}}']),
    (_label(_call("cancel_order", order_id="A1", reason="no longer needed")),
     ['{"name": "cancel_order", "arguments": {"order_id": "A1", "reason": "no longer needed"}}',
      '{"name": "cancel_order", "arguments": {"order_id": "A1", "reason": "changed mind"}}',
      '{"name": "get_order", "arguments": {"order_id": "A1"}}', "Done."]),
    (_label({"type": "message", "content": "Your refund of $42.50 for order A1 goes to mia@x.com."}),
     ["Refund of $42.50 for A1 sent to mia@x.com.", "Your refund for A1 is on its way.", "Refund issued: 42.5.",
      '{"name": "get_order", "arguments": {"order_id": "A1"}}']),
    (_label({"type": "message", "content": "Is there anything else I can help you with?"}),
     ["Anything else?", "Bye.", '{"name": "get_order", "arguments": {"order_id": "A1"}}', ""]),
    ("12", ["12", "13", "", "twelve"]),
]


def _reference_toolcall():
    return load_by_path("_anchored_ref_toolcall", RECIPES / "latent" / "stage0_teacher" / "toolcall.py")


def synthetic(seed: int, prompts: int = 10) -> dict:
    """One step: rows prompt-major in groups of G, each with label, reply text, thinking / generated tokens, L_off, g."""
    rng = random.Random(seed)
    tc = _reference_toolcall()
    out = {k: [] for k in ("label", "reply", "think", "gen", "l_off", "g", "correct")}
    for p in range(prompts):
        label, replies = PROMPTS[(p + seed) % len(PROMPTS)]
        l_off, g = rng.choice([30.0, 120.0, 700.0]), [0.0, 1.0, 0.4, rng.random()][p % 4]
        for _ in range(G):
            reply = rng.choice(replies)
            think = rng.randint(0, 3000)
            if label.startswith("toolcall:"):
                c = float(tc.matches(label, reply)) if reply else 0.0
            else:
                c = float(reply == label)
            out["label"].append(label)
            out["reply"].append(reply)
            out["think"].append(think)
            out["gen"].append(think + 1 + rng.randint(1, 60))  # thinking, close, reply
            out["l_off"].append(l_off)
            out["g"].append(g)
            out["correct"].append(c)
    return out


def reference_rewards(b: dict, sig: dict) -> dict:
    """The reference rewards on the same rollouts (length in tokens; target = the prompt's OFF length)."""
    tc = _reference_toolcall()
    obj = reference_objectives()
    ns = {"json": json, "math": math, "gate": obj.gate, "TOOLCALL_PREFIX": "toolcall:",
          "message_coverage": tc.message_coverage, "expected_of": tc.expected_of, "partial_credit": tc.partial_credit,
          "is_write": tc.is_write, "ungrounded_ids": tc.ungrounded_ids,
          "score": lambda r, t: {"acc": r["_c"]}}  # fmt: skip
    rewards_of = reference_function(TRAIN_PY, "rewards_of", ns)
    rows = [{"label": lab, "off_steps": lo, "_c": c, "messages": []}
            for lab, lo, c in zip(b["label"], b["l_off"], b["correct"])]  # fmt: skip
    outs = [SimpleNamespace(bad=False, closed=True, thinking=True, think=t, gen=[0] * n) for t, n in zip(b["think"], b["gen"])]
    return rewards_of(rows, outs, b["reply"], {"latency": "tokens", "agent_signals": sig}, {}, group=G)


def ours(b: dict, sig: dict) -> tuple[list[float], list[float]]:
    steps = [1.0 + n for n in b["gen"]]
    correct, ok, w, steps = adv.agent_signal_rewards(b["label"], b["reply"], b["think"], b["correct"], steps, sig)
    return correct, adv.signal_speed_rewards(steps, b["l_off"], ok, w)


SIGS = [SIGNALS, {**SIGNALS, "msg_speed": 0.0}, {"think_only": True, "reply_speed": True}, {"partial": True}]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("sig", SIGS, ids=["default", "default_msg0", "reply_speed", "partial_only"])
def test_rewards_match_reference(seed: int, sig: dict) -> None:
    b = synthetic(seed)
    ref = reference_rewards(b, sig)
    correct, speed = ours(b, sig)
    assert correct == pytest.approx(ref["correct"], abs=1e-12)
    assert speed == pytest.approx(ref["speed"], abs=1e-12)


@pytest.mark.parametrize("seed", range(3))
def test_advantages_match_reference(seed: int) -> None:
    b = synthetic(seed)
    ref = reference_rewards(b, SIGNALS)
    obj = reference_objectives()
    rew = {"correct": ref["correct"], "speed": ref["speed"]}
    weights = {"correct": 1.0, "speed": 1.0, "capped": 0.0, "wrong_long": 0.0}
    scale = {"speed": b["g"]}
    stats = obj.gdpo_stats(obj.gdpo_sums(rew, weights, G, scale=scale))
    want = obj.advantages(rew, weights, G, "gdpo", batch_stats=stats, scale=scale)
    correct, speed = ours(b, SIGNALS)
    got = adv.signal_gdpo_advantages(correct, speed, b["g"], G)
    assert torch.allclose(got, want, atol=TOL, rtol=0), (got - want).abs().max()


def test_signals_change_the_rewards() -> None:
    """Sanity: on agent rows the default signals are not a no-op (partial credit, coverage, thinking-only length)."""
    b = synthetic(0)
    plain = adv.speed_rewards(b["correct"], b["gen"], b["l_off"])
    correct, speed = ours(b, SIGNALS)
    assert correct != b["correct"]
    assert speed != plain
    rows = [i for i, lab in enumerate(b["label"]) if not lab.startswith("toolcall:")]
    assert rows and all(correct[i] == b["correct"][i] and speed[i] == plain[i] for i in rows)


def test_tool_speed_zero_removes_the_length_reward_on_agent_turns_only() -> None:
    """``tool_speed: 0``: no length reward on any next-action row; correctness and the other rows are unchanged."""
    b = synthetic(0)
    base_c, base_s = ours(b, SIGNALS)
    c, s = ours(b, {**SIGNALS, "tool_speed": 0.0})
    tool = [lab.startswith("toolcall:") for lab in b["label"]]
    assert any(tool) and not all(tool)
    assert c == base_c
    assert all(x == 0.0 for x, t in zip(s, tool) if t)
    assert [x for x, t in zip(s, tool) if not t] == [x for x, t in zip(base_s, tool) if not t]
    half_c, half_s = ours(b, {**SIGNALS, "tool_speed": 0.5})
    assert half_s == pytest.approx([x * (0.5 if t else 1.0) for x, t in zip(base_s, tool)])


def test_msg_gate_floor_raises_only_message_gates_and_is_opt_in() -> None:
    """``msg_gate_floor``: message steps' gate becomes at least the floor; other rows and an unset floor are unchanged."""
    g, is_msg = [0.0, 0.2, 0.9, 0.0], [True, True, True, False]
    assert adv.msg_gate_floor(g, is_msg, 0.5) == [0.5, 0.5, 0.9, 0.0]
    assert adv.msg_gate_floor(g, is_msg, None) == g
    assert "msg_gate_floor" in adv.AGENT_SIGNAL_KEYS


def test_unknown_signal_is_rejected() -> None:
    with pytest.raises(ValueError, match="grounded"):
        adv.agent_signal_rewards(["toolcall:{}"], [""], [0], [0.0], [1.0], {"grounded": True})


def _logs(b: dict) -> list[list[dict]]:
    """Two-turn Stage-2 message logs: thinking + own close (or a forced close at the cap), then the reply."""
    logs = []
    for i, (think, gen, reply) in enumerate(zip(b["think"], b["gen"], b["reply"])):
        prompt = torch.arange(5) + 100 * (i // G)
        forced = i % 5 == 0
        reply_ids = torch.full((gen - think - 1,), 9)
        if forced:  # cap reached: the environment appends the close
            first = {"role": "assistant", "content": "t" * think, "token_ids": torch.full((think,), 3)}
            env = {"role": "environment", "content": CLOSE, "token_ids": torch.tensor([CLOSE_ID])}
        else:
            first = {"role": "assistant", "content": "t" * think + CLOSE,
                     "token_ids": torch.cat([torch.full((think,), 3), torch.tensor([CLOSE_ID])])}  # fmt: skip
            env = {"role": "environment", "content": "", "token_ids": torch.zeros(0, dtype=torch.long)}
        second = {"role": "assistant", "content": reply + EOT, "token_ids": reply_ids}
        logs.append([{"role": "user", "content": "q", "token_ids": prompt}, first, env, second])
    return logs


def test_estimator_reads_think_and_reply_from_message_logs() -> None:
    b = synthetic(4, prompts=5)
    logs = _logs(b)
    assert [adv.think_tokens(m, CLOSE_ID) for m in logs] == b["think"]
    assert [adv.reply_text(m, CLOSE, EOT) for m in logs] == b["reply"]
    gen = [len(adv.generated_ids(m)) for m in logs]
    assert gen == b["gen"]
    infos = [{"label": lab, "L_off": lo, "g": g} for lab, lo, g in zip(b["label"], b["l_off"], b["g"])]
    width = max(5 + x for x in gen)
    mask = torch.zeros(len(gen), width)
    for i, x in enumerate(gen):
        mask[i, 5 : 5 + x] = 1
    prompt_ids = torch.stack([m[0]["token_ids"] for m in logs])
    est = adv.GatedGDPOEstimator(G, close_id=CLOSE_ID, agent_signals=SIGNALS, close_text=CLOSE, eot_text=EOT)
    out = est.compute_advantage(prompt_ids, torch.tensor(b["correct"]), mask, {"message_log": logs, "extra_env_info": infos})
    correct, speed = ours(b, SIGNALS)
    want = adv.signal_gdpo_advantages(correct, speed, b["g"], G)
    assert torch.allclose(out[:, 0], want)
    assert torch.equal(est.keep, want != 0)
    assert adv.STEP_METRICS["anchored/tool_share"] == pytest.approx(0.8)


def test_estimator_without_signals_is_unchanged() -> None:
    est = adv.GatedGDPOEstimator(G)
    assert est.agent_signals == {}


def test_capped_msg_rollouts_take_no_negative_advantage() -> None:
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.advantage import capped_msg_rollouts, clamp_nonneg

    rows = capped_msg_rollouts([True, True, True, False], [True, True, False, True], [192, 6144, 50, 100], 192)
    assert rows == [True, False, False, False]  # a natural thinking-cap hit (6144) is not the exploration cap
    assert capped_msg_rollouts([True], [True], [10], None) == [False]  # off by default
    adv = torch.tensor([-1.0, -1.0, 0.5, -0.2])
    assert clamp_nonneg(adv, [True, False, True, False]).tolist() == [0.0, -1.0, 0.5, -0.2]


def test_nonmsg_tool_speed_zero_keeps_the_length_reward_on_message_steps_only() -> None:
    """v8.2 ``nonmsg_tool_speed: 0``: tool-call steps lose the length reward, message steps and other rows keep it."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.kl_split import is_message_label

    b = synthetic(0)
    base_c, base_s = ours(b, SIGNALS)
    c, s = ours(b, {**SIGNALS, "nonmsg_tool_speed": 0.0})
    tool = [lab.startswith("toolcall:") and not is_message_label(lab) for lab in b["label"]]
    assert c == base_c
    assert all(x == 0.0 for x, t in zip(s, tool) if t)
    assert [x for x, t in zip(s, tool) if not t] == [x for x, t in zip(base_s, tool) if not t]
