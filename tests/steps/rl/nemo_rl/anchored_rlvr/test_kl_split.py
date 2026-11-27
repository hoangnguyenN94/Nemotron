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

"""Split KL: per-row coefficients, the estimator's ``kl_scale``, and the loss subclass (against a stand-in of
NeMo-RL's loss module with the same structure: ``penalty * calculate_kl(..., importance_sampling_weights=w)``)."""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import kl_split as ks  # noqa: E402

SPLIT = {"default": 0.02, "tool": 0.05}


def test_row_coefficients() -> None:
    assert ks.row_kl_coef(SPLIT, 'toolcall:{"type": "message"}', "areal/airline") == 0.05
    assert ks.row_kl_coef(SPLIT, "12", "math/gsm8k") == 0.02
    assert ks.row_kl_coef({**SPLIT, "math": 0.01}, "12", "math/gsm8k") == 0.01
    assert ks.row_kl_coef({"default": 0.02}, "toolcall:{}", "areal/airline") == 0.02  # no tool key: default
    infos = [{"label": "toolcall:{}", "domain": "x"}, {"label": "3", "domain": "math"}, None]
    assert ks.kl_scales(SPLIT, infos) == pytest.approx([2.5, 1.0, 1.0])


@pytest.mark.parametrize(
    "split, ok",
    [(SPLIT, True), ({"tool": 0.05}, False), ({"default": 0.0, "tool": 0.05}, False), ({"default": 0.02, "tool": -1}, False)],
)
def test_check(split, ok) -> None:
    assert (not ks.check_kl_split(split)) is ok


def _fake_nemo_rl(monkeypatch):
    """A stand-in for nemo_rl.algorithms.loss.loss_functions: KL term = penalty * calculate_kl(w=...), token mean;
    two diagnostic calculate_kl calls without importance weights."""
    lf = types.ModuleType("nemo_rl.algorithms.loss.loss_functions")

    def calculate_kl(logprobs, logprobs_reference, importance_sampling_weights=None, **_):
        r = logprobs_reference - logprobs
        kl = torch.exp(r) - r - 1
        return kl if importance_sampling_weights is None else kl * importance_sampling_weights

    class ClippedPGLossFn:
        def __init__(self, penalty):
            self.reference_policy_kl_penalty = penalty

        def __call__(self, next_token_logprobs=None, data=None):
            mask = data["token_mask"]
            # module-global lookup, as in NeMo-RL (``from nemo_rl.algorithms.utils import calculate_kl``)
            diag = lf.calculate_kl(logprobs=next_token_logprobs, logprobs_reference=data["generation_logprobs"])
            kl = self.reference_policy_kl_penalty * lf.calculate_kl(
                logprobs=next_token_logprobs,
                logprobs_reference=data["reference_policy_logprobs"],
                importance_sampling_weights=torch.ones_like(next_token_logprobs),
            )
            return (kl * mask).sum() / mask.sum(), {"diag": float((diag * mask).sum())}

    lf.calculate_kl, lf.ClippedPGLossFn = calculate_kl, ClippedPGLossFn
    for name in ("nemo_rl", "nemo_rl.algorithms", "nemo_rl.algorithms.loss"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "nemo_rl.algorithms.loss.loss_functions", lf)
    sys.modules["nemo_rl.algorithms.loss"].loss_functions = lf
    return lf


def _batch(b=4, s=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    lp = -torch.rand(b, s, generator=g) * 3
    return lp, {
        "token_mask": (torch.rand(b, s, generator=g) > 0.2).float(),
        "reference_policy_logprobs": lp + torch.randn(b, s, generator=g) * 0.3,
        "generation_logprobs": lp + torch.randn(b, s, generator=g) * 0.1,
    }


def test_loss_scales_only_the_kl_term(monkeypatch) -> None:
    lf = _fake_nemo_rl(monkeypatch)
    mod = importlib.reload(ks)
    assert mod.SplitKLLossFn is not None
    lp, data = _batch()
    base = lf.ClippedPGLossFn(0.02)
    split = mod.SplitKLLossFn(0.02)
    # no kl_scale: identical to the stock loss
    assert torch.equal(split(lp, dict(data))[0], base(lp, dict(data))[0])
    # per-row scale: equal to per-row coefficients applied to the per-token KL
    scale = torch.tensor([1.0, 2.5, 1.0, 2.5])
    got, met = split(lp, {**data, "kl_scale": scale})
    r = data["reference_policy_logprobs"] - lp
    per_tok = (torch.exp(r) - r - 1) * (0.02 * scale)[:, None]
    want = (per_tok * data["token_mask"]).sum() / data["token_mask"].sum()
    assert torch.allclose(got, want)
    # diagnostics unscaled, and calculate_kl restored afterwards
    assert met["diag"] == pytest.approx(base(lp, dict(data))[1]["diag"])
    assert lf.calculate_kl.__name__ == "calculate_kl"
    # all-ones scale == stock loss
    assert torch.allclose(split(lp, {**data, "kl_scale": torch.ones(4)})[0], base(lp, dict(data))[0])


def test_estimator_writes_kl_scale() -> None:
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.advantage import GatedGDPOEstimator

    est = GatedGDPOEstimator(2, kl_split=SPLIT)
    est.kl_scale = torch.tensor(ks.kl_scales(SPLIT, [{"label": "toolcall:{}"}, {"label": "1"}]))
    est.keep = torch.tensor([True, True])
    td = {"sample_mask": torch.ones(2)}
    est.apply_sample_mask(td)
    assert torch.equal(td["kl_scale"], torch.tensor([2.5, 1.0]))
    assert GatedGDPOEstimator(2).kl_split == {}


def test_msg_key_gives_message_steps_their_own_coefficient_and_is_opt_in() -> None:
    msg, call = 'toolcall:{"type": "message", "content": "Hi"}', 'toolcall:{"name": "get_user", "arguments": {}}'
    split = {**SPLIT, "msg": 0.02}
    assert ks.row_kl_coef(split, msg, "tool/conv") == 0.02
    assert ks.row_kl_coef(split, call, "tool/conv") == 0.05  # function calls keep the tool coefficient
    assert ks.row_kl_coef(split, "12", "math/gsm8k") == 0.02
    assert ks.row_kl_coef(SPLIT, msg, "tool/conv") == 0.05  # without msg: unchanged behaviour
    assert ks.is_message_label(f"toolcall:[{msg[9:]}]") and not ks.is_message_label("toolcall:not json")
