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

"""v16 Stage 2: reasoning rows whose own correct thinking is long are scored on correctness only."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import advantage as adv

BUDGET = {"tool": [20, 160], "msg": [60, 400], "g_tighten": 0.5, "min_think": 4, "lam": 0.5}


def test_long_reasoning_rows_get_no_length_pressure() -> None:
    cfg = dict(BUDGET, reason_exempt_trace=2000)
    # reasoning rows: own trace 2,500 tokens (exempt), 800 tokens (pressured), no trace (pressured); one agent row
    s, used = adv.budget_scores([3000, 3000, 3000, 25], [False, False, False, True], [False] * 4,
                                [0.5, 0.5, 0.5, 1.0], [0.6, 0.6, 0.6, 0.0], [1, 1, 1, 1], cfg,
                                [2500, 800, None, 40])  # fmt: skip
    assert s[0] == 0.0 and used[0] == 0.0  # long own thinking: correctness only
    assert s[1] == pytest.approx(0.5 * 0.6)  # the Stage 2 term as before
    assert s[2] == pytest.approx(0.5 * 0.6)
    assert s[3] == pytest.approx(20 / 25)  # agent rows unchanged: budget max(20, 40 x (1 - 0.5)) = 20 vs 25 thinking tokens


def test_without_the_key_nothing_changes() -> None:
    s, _ = adv.budget_scores([3000], [False], [False], [0.5], [0.6], [1], BUDGET, [2500])
    assert s[0] == pytest.approx(0.5 * 0.6)


def test_v16_stage2_config_has_no_voice_terms() -> None:
    p = Path(__file__).resolve().parents[5] / "src/nemotron/steps/rl/nemo_rl/anchored_rlvr/config/n35_v16_stage2.yaml"
    cfg = yaml.safe_load(p.read_text())
    v = cfg["anchored"]["v11"]
    assert "pre_tool" not in v and "reply_len" not in v  # no voice data in Stage 2
    assert v["budget"]["reason_exempt_trace"] == 2000
    assert cfg["anchored"]["kl_split"] == {"default": 0.01, "tool": 0.03}
    assert cfg["defaults"] == "n35_stage2.yaml"


# --- v16 RL: neutral silence, no done-claims, voice first-step budget, empty penalty ---

CALL_TXT = "<tool_call>\n<function=get_order>\n<parameter=order_id>\n42\n</parameter>\n</function>\n</tool_call>"


def test_neutral_silence_only_pays_first_call_lead_ins() -> None:
    lead = "Let me pull up your order now.\n" + CALL_TXT
    replies = [lead, CALL_TXT, lead, CALL_TXT, lead]
    is_call = [True] * 5
    want = [True, True, True, False, False]  # voice first, voice first (silent), voice chained (talks), plain silent, plain talks
    first = [True, True, False, None, None]
    r = adv.pre_tool_rewards(replies, is_call, want, [1.0] * 5, 20, first, [None] * 5, neutral=True)
    assert r == [1.0, 0.0, -1.0, 0.0, -1.0]
    old = adv.pre_tool_rewards(replies, is_call, want, [1.0] * 5, 20, first, [None] * 5)
    assert old[3] == 1.0  # without neutral, plain silence was paid (the v15.1 imbalance)


def test_no_claims_blocks_done_lead_ins() -> None:
    done = "I've updated your order already.\n" + CALL_TXT
    r = adv.pre_tool_rewards([done], [True], [True], [1.0], 20, [True], [None], neutral=True, no_claims=True)
    assert r == [0.0]


def test_voice_first_budget_is_tighter() -> None:
    cfg = dict(BUDGET, voice_first=[8, 40])
    s, used = adv.budget_scores([80, 80], [True, True], [False, False], [0.0, 0.0], [0, 0], [1, 1], cfg,
                                [200, 200], [True, False])  # fmt: skip
    assert used[0] == 40 and s[0] == pytest.approx(40 / 80)  # voice first step: capped at 40 tokens
    assert used[1] == 160 and s[1] == 1.0  # ordinary tool step: up to 160


def test_v16_rl_config() -> None:
    p = Path(__file__).resolve().parents[5] / "src/nemotron/steps/rl/nemo_rl/anchored_rlvr/config/n35_v16_rl.yaml"
    cfg = yaml.safe_load(p.read_text())
    v = cfg["anchored"]["v11"]
    assert cfg["defaults"] == "n35_v16_stage2.yaml"
    assert v["pre_tool"]["neutral"] and v["pre_tool"]["natural"] and v["pre_tool"]["no_claims"]
    assert v["empty_penalty"] == 0.5 and v["budget"]["voice_first"] == [8, 40]
    assert v["reply_len"]["words_voice"] == 40 and v["reply_len"]["words"] >= 300
    assert set(v) <= adv.V11_KEYS


def test_v16_rlead_config() -> None:
    p = Path(__file__).resolve().parents[5] / "src/nemotron/steps/rl/nemo_rl/anchored_rlvr/config/n35_v16_rlead.yaml"
    cfg = yaml.safe_load(p.read_text())
    v = cfg["anchored"]["v11"]
    assert cfg["defaults"] == "n35_v16_rl.yaml"
    assert v["pre_tool"]["w"] == 1.0 and v["pre_tool"]["neutral"] and v["pre_tool"]["natural"] and v["pre_tool"]["no_claims"]
    assert set(v) <= adv.V11_KEYS
    assert "stage2_v16_lead.jsonl" in cfg["data"]["train"]["data_path"]


def test_v17_rl_config() -> None:
    from omegaconf import OmegaConf

    d = Path(__file__).resolve().parents[5] / "src/nemotron/steps/rl/nemo_rl/anchored_rlvr/config"
    cfg = yaml.safe_load((d / "n35_v17_rl.yaml").read_text())
    v = cfg["anchored"]["v11"]
    assert cfg["defaults"] == "n35_v16_rlead.yaml"
    assert v["budget"] == {"voice_first": [4, 16]}
    assert set(v) <= adv.V11_KEYS
    assert "stage2_v17.jsonl" in cfg["data"]["train"]["data_path"]
    # merged over its parents, the other budget keys survive and only voice_first changes
    chain = [yaml.safe_load((d / f).read_text()) for f in ("n35_v16_rl.yaml", "n35_v16_rlead.yaml", "n35_v17_rl.yaml")]
    for c in chain:
        c.pop("defaults", None)
    b = OmegaConf.to_container(OmegaConf.merge(*chain), resolve=False)["anchored"]["v11"]["budget"]
    assert b["voice_first"] == [4, 16] and b["tool"] == [20, 160] and b["msg"] == [60, 400]


def test_v172_rl_config_and_reply_budget() -> None:
    from omegaconf import OmegaConf

    d = Path(__file__).resolve().parents[5] / "src/nemotron/steps/rl/nemo_rl/anchored_rlvr/config"
    cfg = yaml.safe_load((d / "n35_v172_rl.yaml").read_text())
    assert cfg["defaults"] == "n35_v17_rl.yaml"
    chain = [yaml.safe_load((d / f).read_text()) for f in ("n35_v16_rl.yaml", "n35_v16_rlead.yaml", "n35_v17_rl.yaml", "n35_v172_rl.yaml")]
    for c in chain:
        c.pop("defaults", None)
    m = OmegaConf.to_container(OmegaConf.merge(*chain), resolve=False)
    b = m["anchored"]["v11"]["budget"]
    assert b["voice_first"] == [4, 32] and b["voice_first_msg"] == [8, 64] and b["tool"] == [20, 160] and b["msg"] == [60, 400]
    assert "stage2_v17.jsonl" in m["data"]["train"]["data_path"]
    # a first-step reply in voice mode uses voice_first_msg; other replies keep the msg range (g = 0: top of the range)
    bc = {"tool": [20, 160], "msg": [60, 400], "voice_first": [4, 32], "voice_first_msg": [8, 64], "min_think": 4}
    s, used = adv.budget_scores([100, 100, 100], [True, True, True], [True, True, False], [0.0, 0.0, 0.0], [1.0] * 3, [1.0] * 3, bc,
                                trace=None, voice_first=[False, False, True], voice_first_msg=[True, False, False])
    assert used == [64.0, 400.0, 32.0]
    assert abs(s[0] - 0.64) < 1e-9 and s[1] == 1.0 and abs(s[2] - 0.32) < 1e-9


def test_v173_rl_config() -> None:
    from omegaconf import OmegaConf

    d = Path(__file__).resolve().parents[5] / "src/nemotron/steps/rl/nemo_rl/anchored_rlvr/config"
    cfg = yaml.safe_load((d / "n35_v173_rl.yaml").read_text())
    assert cfg["defaults"] == "n35_v172_rl.yaml"
    files = ("n35_v16_rl.yaml", "n35_v16_rlead.yaml", "n35_v17_rl.yaml", "n35_v172_rl.yaml", "n35_v173_rl.yaml")
    chain = [yaml.safe_load((d / f).read_text()) for f in files]
    for c in chain:
        c.pop("defaults", None)
    m = OmegaConf.to_container(OmegaConf.merge(*chain), resolve=False)
    b = m["anchored"]["v11"]["budget"]
    assert b["voice_first"] == [4, 32] and b["voice_first_msg"] is None
    assert "stage2_v173.jsonl" in m["data"]["train"]["data_path"]
    assert "15" in str(m["grpo"]["max_num_steps"]) and m["checkpointing"]["save_period"] == 5
    # with voice_first_msg unset, a first-step voice reply falls back to the msg range
    bc = {"tool": [20, 160], "msg": [60, 400], "voice_first": [4, 32], "voice_first_msg": None, "min_think": 4}
    s, used = adv.budget_scores([100, 100], [True, True], [True, False], [0.0, 0.0], [1.0] * 2, [1.0] * 2, bc,
                                trace=None, voice_first=[False, True], voice_first_msg=[True, False])
    assert used == [400.0, 32.0]
