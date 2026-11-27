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

"""v11 (opt-in ``anchored.v11``): adaptive no-think, reply-length reward, speak-before-tools reward."""

from __future__ import annotations

import json

import pytest
import torch

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import advantage as adv
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.processor import v11_pre_tool, with_system_note
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap import (
    apply_nothink,
    apply_reply_cap,
    nothink_marker,
    reply_cap_marker,
)
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.runner import check_v11

G = 8
CLOSE, EOT, CLOSE_ID = "</think>", "<|im_end|>", 7
SIGNALS = {"think_only": True, "partial": True, "msg_cover": 0.5, "write_speed": 0.0, "tool_speed": 1.0}
CALL = "toolcall:" + json.dumps({"type": "function_call", "name": "get_order", "arguments": {"order_id": "A1"}})
MSG = "toolcall:" + json.dumps({"type": "message", "content": "Your order ships today."})
TOOL_TEXT = "<tool_call>\n<function=get_order>\n<parameter=order_id>\nA1\n</parameter>\n</function>\n</tool_call>"


# --- the worker sentinel ---------------------------------------------------------------------------------------------


def test_nothink_draw_under_p_forces_and_hides_the_marker() -> None:
    stops, forced = apply_nothink([nothink_marker(0.25, CLOSE_ID, 1024), "x"], draw=0.1)
    assert stops == ["x"] and forced == (CLOSE_ID, 1024)


def test_nothink_draw_over_p_leaves_the_rollout_alone() -> None:
    assert apply_nothink([nothink_marker(0.25, CLOSE_ID, 1024)], draw=0.9) == (None, None)
    assert apply_nothink(["x"], draw=0.0) == (["x"], None)
    assert apply_nothink(None) == (None, None)


def test_forced_rollout_gets_the_reply_cap_through_the_existing_marker() -> None:
    # the worker swaps the no-think sentinel for the reply-cap sentinel; _build_sampling_params then caps the reply
    _, forced = apply_nothink([nothink_marker(1.0, CLOSE_ID, 512)], draw=0.0)
    assert apply_reply_cap([reply_cap_marker(forced[1])], 6144, 6144) == (None, 512)


# --- the processor ---------------------------------------------------------------------------------------------------


def test_pre_tool_instruction_is_deterministic_and_on_agent_rows_only() -> None:
    cfg = {"share": 0.5, "text": "Say one short sentence before a tool call."}
    rows = [{"id": f"r{i}", "label": CALL} for i in range(400)]
    picks = [v11_pre_tool(r, cfg) for r in rows]
    assert picks == [v11_pre_tool(r, cfg) for r in rows]
    assert 0.4 < sum(p is not None for p in picks) / len(picks) < 0.6
    assert v11_pre_tool({"id": "x", "label": "math:4"}, cfg) is None
    assert v11_pre_tool({"id": "x", "label": CALL}, None) is None
    assert all(v11_pre_tool(r, {**cfg, "share": 1.0}) for r in rows[:20])


def test_system_note_appends_or_inserts() -> None:
    out = with_system_note([{"role": "system", "content": "Policy."}, {"role": "user", "content": "hi"}], "NOTE")
    assert out[0]["content"] == "Policy.\n\nNOTE" and len(out) == 2
    out = with_system_note([{"role": "user", "content": "hi"}], "NOTE")
    assert out[0] == {"role": "system", "content": "NOTE"} and len(out) == 2


# --- the rewards -----------------------------------------------------------------------------------------------------


def test_preamble_and_reward_follow_the_instruction() -> None:
    assert adv.preamble("Let me check." + TOOL_TEXT) == "Let me check."
    assert adv.preamble(TOOL_TEXT) == ""
    assert adv.preamble("no call") is None
    replies = ["Let me check." + TOOL_TEXT, TOOL_TEXT, "Let me check." + TOOL_TEXT, TOOL_TEXT, "a " * 40 + TOOL_TEXT]
    want = [True, True, False, False, True]
    got = adv.pre_tool_rewards(replies, [True] * 5, want, [1.0] * 5, max_words=30)
    assert got == [1.0, 0.0, 0.0, 1.0, 0.0]
    # wrong action: nothing; message steps or rows without the flag: nothing
    assert adv.pre_tool_rewards(replies[:1], [True], [True], [0.0], 30) == [0.0]
    assert adv.pre_tool_rewards(replies[:1], [False], [True], [1.0], 30) == [0.0]
    assert adv.pre_tool_rewards(replies[:1], [True], [None], [1.0], 30) == [0.0]


def test_reply_length_reward_only_on_message_steps() -> None:
    r = adv.reply_len_rewards(["one two three", "w " * 80, "w " * 80], [True, True, False], [1.0, 1.0, 1.0], 40)
    assert r == [1.0, 0.5, 0.0]
    assert adv.reply_len_rewards(["hi"], [True], [0.0], 40) == [0.0]


def test_check_v11() -> None:
    base = {"stage": 2, "agent_signals": SIGNALS, "reply_cap": 1024}
    assert check_v11({**base, "v11": {"nothink": {"agent": 0.25}}}) == []
    assert check_v11({**base, "v11": None}) == []
    assert any("stage 2" in p for p in check_v11({**base, "stage": 1, "v11": {"reply_len": {}}}))
    assert any("reply_cap" in p for p in check_v11({**base, "reply_cap": None, "v11": {"nothink": {"agent": 0.2}}}))
    assert any("unsupported" in p for p in check_v11({**base, "v11": {"bogus": 1}}))
    assert any("text" in p for p in check_v11({**base, "v11": {"pre_tool": {"share": 0.5}}}))


# --- the estimator end to end ----------------------------------------------------------------------------------------


def _rollout(prompt: torch.Tensor, *, think: int, reply: str, nothink: str | None) -> list[dict]:
    """A Stage-2 message log. ``nothink``: "forced" (close appended by the worker, log-prob 0) or "free" (sampled)."""
    user = {"role": "user", "content": "q", "token_ids": prompt}
    reply_ids = torch.full((max(1, len(reply.split())),), 9)
    if nothink:
        lp0 = 0.0 if nothink == "forced" else -0.7
        ids = torch.cat([torch.tensor([CLOSE_ID]), reply_ids])
        lps = torch.cat([torch.tensor([lp0]), torch.full((len(reply_ids),), -0.1)])
        first = {"role": "assistant", "content": CLOSE + reply + EOT, "token_ids": ids, "generation_logprobs": lps}
        return [user, first]
    ids = torch.cat([torch.full((think,), 3), torch.tensor([CLOSE_ID])])
    first = {"role": "assistant", "content": "t" * think + CLOSE, "token_ids": ids,
             "generation_logprobs": torch.full((len(ids),), -0.2)}  # fmt: skip
    env = {"role": "environment", "content": "", "token_ids": torch.zeros(0, dtype=torch.long)}
    second = {"role": "assistant", "content": reply + EOT, "token_ids": reply_ids,
              "generation_logprobs": torch.full((len(reply_ids),), -0.1)}  # fmt: skip
    return [user, first, env, second]


def _run(v11: dict, specs: list[tuple], label: str, correct: list[float], pre_tool: bool | None = True):
    prompt = torch.arange(5)
    logs = [_rollout(prompt, think=t, reply=r, nothink=nt) for t, r, nt in specs]
    infos = [{"label": label, "L_off": 20.0, "g": 0.75, "pre_tool": pre_tool} for _ in specs]
    gen = [len(adv.generated_ids(m)) for m in logs]
    mask = torch.zeros(len(gen), 5 + max(gen))
    for i, x in enumerate(gen):
        mask[i, 5 : 5 + x] = 1
    est = adv.GatedGDPOEstimator(G, close_id=CLOSE_ID, agent_signals=SIGNALS, close_text=CLOSE, eot_text=EOT, v11=v11)
    out = est.compute_advantage(torch.stack([m[0]["token_ids"] for m in logs]), torch.tensor(correct), mask,
                                {"message_log": logs, "extra_env_info": infos})  # fmt: skip
    if v11 and v11.get("nothink"):
        td = {"sample_mask": torch.ones(len(logs))}
        est.apply_sample_mask(td)
        assert td["nt_forced"].tolist() == [float(nt == "forced") for _, _, nt in specs]
    return out[:, 0], logs


def test_nothink_flags_tell_forced_from_free() -> None:
    p = torch.arange(5)
    logs = [_rollout(p, think=0, reply="hi", nothink="forced"), _rollout(p, think=0, reply="hi", nothink="free"),
            _rollout(p, think=30, reply="hi", nothink=None)]  # fmt: skip
    assert adv.nothink_flags(logs, CLOSE_ID) == ([True, False, False], [False, True, False])
    assert [adv.think_tokens(m, CLOSE_ID) for m in logs] == [0, 0, 30]


def test_forced_nothink_failures_take_no_negative_advantage() -> None:
    wrong = TOOL_TEXT.replace("get_order", "cancel_order")  # partial credit re-reads the call: a wrong tool scores 0
    specs = [(0, wrong, "forced")] * 2 + [(60, TOOL_TEXT, None)] * 6
    correct = [0.0, 0.0] + [1.0] * 6
    a, _ = _run({"nothink": {"agent": 0.25}}, specs, CALL, correct)
    assert (a[:2] == 0).all() and (a[2:] != 0).any()
    a_off, _ = _run({"nothink": {"agent": 0.25, "nonneg": False}}, specs, CALL, correct)
    assert (a_off[:2] < 0).all()
    assert adv.STEP_METRICS["anchored/nt_forced_share"] == pytest.approx(0.25)
    assert adv.STEP_METRICS["anchored/nt_acc_forced"] == 0.0


def test_correct_nothink_beats_correct_long_thinking() -> None:
    # same correct action: skipping the thinking earns the full length reward (L = 1), long thinking does not
    specs = [(0, TOOL_TEXT, "forced"), (0, TOOL_TEXT, "free")] + [(200, TOOL_TEXT, None)] * 6
    a, _ = _run({"nothink": {"agent": 0.25}}, specs, CALL, [1.0] * 8)
    assert a[0] > a[2] and a[1] > a[2]


def test_instructed_preamble_is_rewarded_and_plain_preamble_is_not() -> None:
    specs = [(30, "Let me pull that up." + TOOL_TEXT, None)] * 4 + [(30, TOOL_TEXT, None)] * 4
    v11 = {"pre_tool": {"w": 0.5, "max_words": 30, "text": "x"}}
    a_instr, _ = _run(v11, specs, CALL, [1.0] * 8, pre_tool=True)
    a_plain, _ = _run(v11, specs, CALL, [1.0] * 8, pre_tool=False)
    assert a_instr[0] > a_instr[4] and a_plain[0] < a_plain[4]
    assert adv.STEP_METRICS["anchored/pre_any_text_plain"] == pytest.approx(0.5)


def test_short_spoken_reply_is_preferred_on_message_steps() -> None:
    short, long_ = "Your order ships today.", "Your order ships today. " + "More detail here. " * 30
    specs = [(30, short, None)] * 4 + [(30, long_, None)] * 4
    a, _ = _run({"reply_len": {"words": 40, "w": 0.5}}, specs, MSG, [1.0] * 8, pre_tool=None)
    assert a[0] > a[4]
    assert adv.STEP_METRICS["anchored/msg_reply_words"] > 40


def test_v11_off_is_the_v8_estimator() -> None:
    specs = [(30 + 10 * i, TOOL_TEXT, None) for i in range(8)]
    correct = [1.0, 0.0] * 4
    a_v8, _ = _run({}, specs, CALL, correct)
    a_v11_noop, _ = _run({"reply_len": {"words": 40, "w": 0.5}}, specs, CALL, correct)  # call row: no message term
    assert torch.allclose(a_v8, a_v11_noop)


# --- the importance weight of the forced close ----------------------------------------------------------------------


def test_forced_close_gets_importance_weight_one() -> None:
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.kl_split import nothink_is_fix

    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 1, 1, 0]], dtype=torch.float32)
    gen = torch.tensor([[0.0, 0.0, 0.0, -0.1, -0.2], [0.0, 0.0, -0.3, -0.1, 0.0]])
    prev = torch.tensor([[0.0, 0.0, -11.0, -0.12, -0.25], [0.0, 0.0, -0.31, -0.1, 0.0]])
    data = {"token_mask": mask, "generation_logprobs": gen, "prev_logprobs": prev, "nt_forced": torch.tensor([1.0, 0.0])}
    out = nothink_is_fix(data)
    w = torch.exp(out["prev_logprobs"] - out["generation_logprobs"])
    assert w[0, 2] == pytest.approx(1.0)  # forced close: weight 1 instead of exp(-11)
    assert torch.equal(out["generation_logprobs"][0, 3:], gen[0, 3:])  # the reply keeps its own weights
    assert torch.equal(out["generation_logprobs"][1], gen[1])  # unforced rollout untouched
    assert data["generation_logprobs"][0, 2] == 0.0  # the input batch is not mutated
    assert nothink_is_fix({**data, "nt_forced": torch.zeros(2)}) is not None
    assert nothink_is_fix({"token_mask": mask}) == {"token_mask": mask}


def test_estimator_flags_forced_rollouts_for_the_loss() -> None:
    specs = [(0, TOOL_TEXT, "forced"), (0, TOOL_TEXT, "free")] + [(60, TOOL_TEXT, None)] * 6
    _, _ = _run({"nothink": {"agent": 0.25}}, specs, CALL, [1.0] * 8)


def test_nothink_constraint_blocks_speed_where_skipping_costs_accuracy() -> None:
    speed = [1.0, 1.0, 0.2, 0.2] + [1.0, 1.0, 0.2, 0.2]
    correct = [0.0, 1.0, 1.0, 1.0] + [1.0, 1.0, 1.0, 0.0]
    nt = [True, True, False, False] * 2
    out = adv.nothink_speed_constraint(speed, correct, nt, 4, 0.05)
    assert out[:4] == [0.0, 0.0, 0.2, 0.2]  # no-think 0.5 vs think 1.0: blocked
    assert out[4:] == speed[4:]  # no-think 1.0 vs think 0.5: kept
    assert adv.nothink_speed_constraint(speed, correct, nt, 4, None) == speed
    assert adv.nothink_speed_constraint(speed, correct, [False] * 8, 4, 0.05) == speed


def test_constraint_turns_a_costly_skip_into_a_loss() -> None:
    wrong = TOOL_TEXT.replace("get_order", "cancel_order")
    specs = [(0, TOOL_TEXT, "free"), (0, wrong, "free"), (0, wrong, "free")] + [(200, TOOL_TEXT, None)] * 5
    correct = [1.0, 0.0, 0.0] + [1.0] * 5
    a_on, _ = _run({"nothink": {"agent": 0.25, "margin": 0.05}}, specs, CALL, correct)
    a_off, _ = _run({"nothink": {"agent": 0.25}}, specs, CALL, correct)
    assert a_on[0] < a_off[0]  # the correct skip in a group where skipping costs accuracy loses its length bonus


# --- v11d correctness-first reward -----------------------------------------------------------------------------------

LEXI = {"nothink": {"agent": 0.375, "reason": 0.375, "reward": "lexi", "lam": 0.5, "margin": 0.05, "g_safe": 0.75}}


def test_safe_groups_live_and_fallback() -> None:
    nt = [True, True, True, False, False, False, False, False]
    assert adv.nothink_safe_groups([1, 1, 1, 1, 1, 1, 1, 1], nt, [0.1] * 8, 8, 0.05) == [True] * 8
    assert adv.nothink_safe_groups([0, 0, 1, 1, 1, 1, 1, 1], nt, [0.9] * 8, 8, 0.05) == [False] * 8
    one = [True] + [False] * 7  # too few no-think rollouts: the harvest solve rate decides
    assert adv.nothink_safe_groups([1] * 8, one, [0.9] * 8, 8, 0.05) == [True] * 8
    assert adv.nothink_safe_groups([1] * 8, one, [0.5] * 8, 8, 0.05) == [False] * 8


def test_correctness_first_ordering() -> None:
    c = [1, 1, 1, 0, 0]
    nt = [True, True, False, True, False]
    safe = [True, False, True, True, True]
    r = adv.correctness_first_rewards(c, nt, safe, [0, 0, 0.3, 0, 1.0], [1.0] * 5, 0.5)
    assert r == [1.5, 1.0, 1.15, 0.0, 0.0]  # safe skip > thinking > unsafe skip > any wrong answer
    assert min(r[:3]) > max(r[3:])


def test_lexi_estimator_rewards_safe_skips_and_holds_unsafe_forced() -> None:
    specs = [(0, TOOL_TEXT, "forced")] * 3 + [(200, TOOL_TEXT, None)] * 5
    a, _ = _run(LEXI, specs, CALL, [1.0] * 8)
    assert (a[:3] > 0).all() and (a[3:] < 0).all()  # all correct, skipping safe: the skips win
    assert adv.STEP_METRICS["anchored/nt_safe_groups"] == 1.0
    wrong = TOOL_TEXT.replace("get_order", "cancel_order")
    specs = [(0, TOOL_TEXT, "forced"), (0, wrong, "forced"), (0, wrong, "forced")] + [(200, TOOL_TEXT, None)] * 5
    a, _ = _run(LEXI, specs, CALL, [1.0, 0.0, 0.0] + [1.0] * 5)
    assert (a[:3] == 0).all()  # skipping unsafe here: forced skips do not move the policy
    assert (a[3:] > 0).all()   # the correct thinking answers win


def test_agent_only_skip_bonus() -> None:
    specs = [(0, "4", "free")] * 3 + [(200, "4", None)] * 5
    cfg = {"nothink": {**LEXI["nothink"], "skip_rows": "agent"}}
    a, _ = _run(cfg, specs, "math:4", [1.0] * 8, pre_tool=None)
    assert (a[:3] < 0).all()  # a reasoning row: a correct skip ranks below correct thinking
    a, _ = _run(LEXI, specs, "math:4", [1.0] * 8, pre_tool=None)
    assert (a[:3] > 0).all()  # without the switch it would be rewarded


def test_forced_think_band() -> None:
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap import MINTHINK_MARKER_PREFIX, apply_min_think

    mark = nothink_marker(0.375, CLOSE_ID, 1024, 0.375, 8)
    assert apply_nothink([mark], draw=0.1) == (None, (CLOSE_ID, 1024))  # forced skip
    stops, forced = apply_nothink([mark, "x"], draw=0.5)  # forced think
    assert forced is None and stops == ["x", f"{MINTHINK_MARKER_PREFIX}8"]
    assert apply_min_think(stops) == (["x"], 8)
    assert apply_nothink([mark], draw=0.9) == (None, None)  # free choice
    old = nothink_marker(0.25, CLOSE_ID, 1024)  # the v11e marker still parses (no forced think)
    assert apply_nothink([old], draw=0.5) == (None, None)
    assert apply_min_think(["x"]) == (["x"], None)


def test_wrong_skip_costs_more_than_wrong_thinking() -> None:
    r = adv.correctness_first_rewards([0, 0, 1], [True, False, True], [True, True, True], [0, 0, 0], [1, 1, 1], 0.5,
                                      wrong_skip=0.5)  # fmt: skip
    assert r == [-0.5, 0.0, 1.5]
    assert adv.correctness_first_rewards([0], [True], [True], [0], [1], 0.5) == [0.0]  # off by default
