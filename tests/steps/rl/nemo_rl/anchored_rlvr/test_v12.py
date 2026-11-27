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

"""v12: skip-thinking calls in the Stage 3 conversation runner are judged by their whole conversation."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
stage3 = pytest.importorskip("nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.stage3")


def _info(ep, reward, think, forced, task="t1"):
    return dict(ep=ep, cut=False, task=task, ep_reward=reward, ep_tokens=1000.0, ep_think=300.0, ep_calls=10,
                label="toolcall:{}", c_kind="tool", forced=forced, c_len=think, c_think=think)  # fmt: skip


def _run(est, infos):
    mask = torch.ones(len(infos), 4)
    out = est.compute_advantage(None, torch.tensor([i["ep_reward"] for i in infos]), mask,
                                {"extra_env_info": infos})  # fmt: skip
    return out[:, 0]


def test_forced_skip_never_negative_and_free_wrong_skip_pays() -> None:
    # 4 conversations of one task: two succeed, two fail; each contributes a thinking call and a skip call
    infos = []
    for ep, r in enumerate([1.0, 1.0, 0.0, 0.0]):
        infos += [_info(ep, r, 120, False), _info(ep, r, 0, ep % 2 == 0)]
    base = stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None)
    v12 = stage3.EpisodeEstimator(w_eff=0.0, call_cost=150, kl_split=None, wrong_skip=0.5, forced_nonneg=True)
    a0, a1 = _run(base, infos), _run(v12, infos)
    # forced skip in a failed conversation (ep 2, sample 5): held at 0 instead of negative
    assert a1[5] == 0.0 and a0[5] < 0
    # free skip in a failed conversation (ep 3, sample 7): 0.5 below the plain conversation advantage
    assert a1[7] == pytest.approx(a0[7] - 0.5)
    # thinking calls unchanged
    assert torch.allclose(a1[0::2], a0[0::2])
    td = {"sample_mask": torch.ones(len(infos))}
    v12.apply_sample_mask(td)
    assert td["nt_forced"].tolist() == [0, 1, 0, 0, 0, 1, 0, 0]
