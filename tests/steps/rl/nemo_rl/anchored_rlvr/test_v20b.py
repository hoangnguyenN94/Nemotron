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

"""v20 Stage B: voice conversations in the Stage 3 runner — speed score, lead-ins kept, success-first advantages."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
stage3 = pytest.importorskip("nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.stage3")

CLOSE, EOT = "</think>", "<|im_end|>"


def test_voice_call_score() -> None:
    s = stage3.voice_call_score
    assert s("message", 20, 20, 15, False, False, 48) == 1.0  # fits the budget
    assert s("message", 100, 44, 30, False, False, 48) == pytest.approx(48 / 144)  # long thinking + reply
    assert s("tool", 20, 10, 8, False, False, 48) == 1.0  # one-sentence thought + line + call
    assert s("tool", 20, 0, 0, False, False, 48) == 0.0  # silent tool call
    assert s("tool", 5, 2, 1, False, False, 48) == 0.0  # a one-word filler is not a line
    assert s("tool", 20, 10, 8, True, False, 48) == 0.0  # claims the action is done
    assert s("tool", 20, 10, 8, False, True, 48) == 0.0  # repeats an earlier line
    assert s("message", 20, 0, 0, False, False, 48) == 0.0  # empty message


def test_spoken_of() -> None:
    lead = "plan</think>Let me pull up your reservation now.<tool_call>{}</tool_call><|im_end|>"
    assert stage3.spoken_of(lead, CLOSE, EOT, "tool") == "Let me pull up your reservation now."
    assert stage3.spoken_of("x</think><tool_call>{}</tool_call>", CLOSE, EOT, "tool") == ""
    assert stage3.spoken_of("x</think> Sure, what is your user id?<|im_end|>", CLOSE, EOT, "message") == "Sure, what is your user id?"
    assert stage3.spoken_of("never closed", CLOSE, EOT, "message") == ""


def test_leadins_reapplied_to_tau2_history() -> None:
    e = stage3.Episode(0, {"task_id": "t", "voice": True})
    assert e.voice and e.suffix == ""
    e.leadins[1] = "Let me check that booking."
    hist = [{"role": "assistant", "content": "Hi! How can I help?"}, {"role": "user", "content": "cancel my trip"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c0"}]}, {"role": "tool", "content": "{}"}]
    e.update({"ok": True, "messages": hist})
    assert e.messages[2]["content"] == "Let me check that booking."
    assert e.messages[0]["content"] == "Hi! How can I help?"
    assert not stage3.Episode(1, {"id": "r", "s2": True, "voice": True}).voice  # Stage 2 rows: voice via pre_tool


def test_render_appends_voice_line() -> None:
    class Tok:
        def apply_chat_template(self, msgs, **kw):
            self.system = msgs[0]["content"]
            return "T"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1]}

    tok, e = Tok(), stage3.Episode(0, {"task_id": "t", "voice": True})
    e.system, e.suffix = "POLICY\n", "\n\nVoice mode: be brief."
    stage3.render(tok, e)
    assert tok.system == "POLICY\n\nVoice mode: be brief."
    e.suffix = ""
    stage3.render(tok, e)
    assert tok.system == "POLICY\n"


def _info(ep, reward, voice_score, c_v, task="t1|voice"):
    return dict(ep=ep, cut=False, task=task, ep_reward=reward, ep_tokens=1000.0, ep_think=300.0, ep_calls=10,
                voice=True, ep_voice=voice_score, label="toolcall:{}", c_kind="tool", c_len=50, c_think=20, c_v=c_v)


def _run(est, infos):
    mask = torch.ones(len(infos), 2)
    return est.compute_advantage(None, torch.tensor([i["ep_reward"] for i in infos]), mask,
                                 {"extra_env_info": infos})[:, 0]  # fmt: skip


def test_success_first_then_speed() -> None:
    # one task, 4 voice conversations: fast success, slow success, fast failure, slow failure
    infos = [_info(0, 1.0, 1.0, 1.0), _info(1, 1.0, 0.2, 0.2), _info(2, 0.0, 1.0, 1.0), _info(3, 0.0, 0.2, 0.2)]
    a = _run(stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None, w_voice=0.5), infos)
    assert a[0] > a[1] > a[2] and a[2] == pytest.approx(a[3])  # speed pays only with success
    a0 = _run(stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None), infos)
    assert a0[0] == pytest.approx(a0[1])  # w_voice 0: the old success-only advantage


def test_all_failed_group_learns_nothing_about_speed() -> None:
    infos = [_info(i, 0.0, v, v) for i, v in enumerate([1.0, 0.5, 0.2, 0.0])]
    a = _run(stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None, w_voice=0.5, voice_beta=0.5), infos)
    assert torch.all(a == 0)


def test_call_voice_term_credits_the_fast_turn_first_call() -> None:
    # 4 successful conversations of one task, each sampled with one turn-first call of different speed
    infos = [_info(i, 1.0, 0.6, v) for i, v in enumerate([1.0, 0.8, 0.4, 0.2])]
    est = stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None, voice_beta=0.5)
    a = _run(est, infos)
    assert a[0] > a[1] > a[2] > a[3]
    infos[1]["c_v"] = None  # not a turn-first call: no voice credit (and the group drops below 3 members)
    t = stage3.call_voice_term(infos, [1.0] * 4, beta=0.5)
    assert t[1] == 0.0
    s2 = [dict(i, s2=True) for i in infos]  # Stage 2 rows carry their score in the conversation advantage
    assert stage3.call_voice_term(s2, [1.0] * 4, beta=0.5) == [0.0] * 4


def test_voice_and_normal_plays_are_separate_groups() -> None:
    infos = [_info(0, 1.0, 1.0, 1.0, task="t1|voice"), _info(1, 1.0, 0.2, 0.2, task="t1|voice"),
             dict(_info(2, 1.0, None, None, task="t1"), voice=False), dict(_info(3, 0.0, None, None, task="t1"), voice=False)]
    a = _run(stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None, w_voice=0.5), infos)
    assert a[0] > 0 > a[1]  # voice group: speed decides between two successes
    assert a[2] > 0 > a[3]  # normal group: success only


def test_anchored_voice_budget() -> None:
    b = stage3.anchored_voice_budget
    assert b(20, 1.0, 16, 1024) == 16.0  # short thought solves it: tight (20 × 0.5 = 10 → clamped to 16)
    assert b(60, 1.0, 16, 1024) == 30.0  # 60 × (1 − 0.5)
    assert b(400, 0.0, 16, 1024) == 400.0  # short thought fails: its natural thinking, no pressure
    assert b(5000, 0.2, 16, 1024) == 1024.0
    assert b(None, 0.8, 16, 1024) == pytest.approx(16 + 1008 * 0.2)  # no anchor: by solve rate only


def test_speed_weight_per_source() -> None:
    # merged Stage B: whole calls success-only (w_voice 0), Stage 2 voice steps carry the speed term (w_voice_s2)
    whole = [dict(_info(i, 1.0, v, None, task="t1|voice"), s2=False) for i, v in enumerate([1.0, 0.2])]
    steps = [dict(_info(2 + i, 1.0, v, v, task="r9"), s2=True, voice=False) for i, v in enumerate([1.0, 0.2])]
    est = stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None, w_voice=0.0, w_voice_s2=0.5)
    a = _run(est, whole + steps)
    assert a[0] == 0.0 and a[1] == 0.0  # whole calls: equal success, no speed credit
    assert a[2] > 0 > a[3]  # Stage 2 voice steps: the faster correct step wins


def test_reason_len_score() -> None:
    # v20e: g × min(1, L_off / L) on correct answers only; no anchor / no solve rate → no length pressure
    assert stage3.reason_len_score(1.0, 1.0, 200, 100) == pytest.approx(1.0)  # at or under the anchor: full score
    assert stage3.reason_len_score(1.0, 1.0, 200, 800) == pytest.approx(0.25)
    assert stage3.reason_len_score(1.0, 0.5, 200, 800) == pytest.approx(0.125)  # scaled by the short-form solve rate
    assert stage3.reason_len_score(0.0, 1.0, 200, 100) == 0.0  # wrong: never rewarded for being short
    assert stage3.reason_len_score(1.0, 0.0, 200, 100) == 0.0
    assert stage3.reason_len_score(1.0, 1.0, None, 100) == 0.0
    assert stage3.is_reason_row({"label": "math:42"}) and stage3.is_reason_row({"label": "ifeval:{}"})
    assert not stage3.is_reason_row({"label": "toolcall:[]"}) and not stage3.is_reason_row({"label": "code:x"})


def test_reason_bonus_prefers_short_correct_answers() -> None:
    # one reasoning row, 4 samples: short correct, long correct, short wrong, long wrong
    rows = [dict(_info(i, r, None, None, task="m1"), s2=True, voice=False, label="math:1", ep_reason=s)
            for i, (r, s) in enumerate([(1.0, 1.0), (1.0, 0.25), (0.0, 0.0), (0.0, 0.0)])]
    a = _run(stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None, w_reason=0.5), rows)
    assert a[0] > a[1] > a[2] and a[2] == pytest.approx(a[3])  # correctness first, then the shorter correct answer
    a0 = _run(stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None), rows)
    assert a0[0] == pytest.approx(a0[1])  # w_reason 0 (v20b / v20d): correctness only, as before


def test_straggler_cut_counts_whole_calls_only() -> None:
    # 256 episodes, 54 whole calls: round 1 (everything active) never cuts; the tail is cut at <= 10% of the 54 calls
    assert not stage3.straggler_cut_now(256, 54, 0.9)
    assert not stage3.straggler_cut_now(25, 54, 0.9)  # the old rule (10% of all 256 episodes = 25.6) cut here
    assert stage3.straggler_cut_now(5, 54, 0.9)
    assert not stage3.straggler_cut_now(5, 54, 1.0)  # cut 1.0 = never cut
    assert not stage3.straggler_cut_now(0, 0, 0.9)  # a step of Stage 2 rows only
