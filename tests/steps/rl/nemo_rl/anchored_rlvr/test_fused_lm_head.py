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

"""Fused lm_head log-probs equal the unfused path (lm_head -> soft-cap -> float32 log_softmax -> gather)."""

import pytest
import torch
import torch.nn.functional as F

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.fused_lm_head import CTX, _wrap_head, fused_next_token_logprobs


def unfused(hidden, weight, bias, ids, softcap=None, filt=None):
    logits = F.linear(hidden.to(weight.dtype), weight, bias)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    x = logits.float()
    if filt is not None:
        x = filt(x)
    lp = torch.log_softmax(x[:, :-1], dim=-1)  # NeMo-RL: drop the last position, then gather input_ids[:, 1:]
    return lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def topk(x, k=7):
    return x.masked_fill(x < x.topk(k, dim=-1).values[..., -1:], float("-inf"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_values_and_grads(dtype, softcap) -> None:
    torch.manual_seed(0)
    B, S, H, V = 2, 23, 16, 97
    ids = torch.randint(0, V, (B, S))
    h0, w0, b0 = torch.randn(B, S, H, dtype=dtype), torch.randn(V, H, dtype=dtype), torch.randn(V, dtype=dtype)
    h1, h2 = h0.clone().requires_grad_(True), h0.clone().requires_grad_(True)
    w1, w2 = w0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    ours = fused_next_token_logprobs(h1, w1, b0, ids, softcap=softcap, chunk=5)
    ref = unfused(h2, w2, b0, ids, softcap=softcap)
    assert ours.shape == (B, S) and ours.dtype == torch.float32 and torch.all(ours[:, -1] == 0)
    tol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(ours[:, :-1], ref, **tol)
    wgt = torch.randn(B, S - 1)
    (ours[:, :-1] * wgt).sum().backward()
    (ref * wgt).sum().backward()
    if dtype == torch.float32:
        torch.testing.assert_close(h1.grad, h2.grad, **tol)
        torch.testing.assert_close(w1.grad, w2.grad, **tol)
        return
    # bf16: summation order differs per chunk; the fused gradients must be as close to the exact (fp32) gradients as
    # the unfused bf16 path's are
    h3, w3 = h0.float().requires_grad_(True), w0.float().requires_grad_(True)
    (unfused(h3, w3, b0.float(), ids, softcap=softcap) * wgt).sum().backward()
    for ours_g, ref_g, exact in ((h1.grad, h2.grad, h3.grad), (w1.grad, w2.grad, w3.grad)):
        err_ours = (ours_g.float() - exact).norm() / exact.norm()
        err_ref = (ref_g.float() - exact).norm() / exact.norm()
        assert err_ours <= 1.5 * err_ref + 1e-3, (float(err_ours), float(err_ref))


def test_topk_filter() -> None:
    torch.manual_seed(2)
    B, S, H, V = 1, 9, 8, 40
    h, w = torch.randn(B, S, H), torch.randn(V, H)
    full = F.linear(h, w)
    ids = torch.cat([torch.zeros(B, 1, dtype=torch.long), full[:, :-1].argmax(-1)], dim=1)  # targets kept by top-k
    torch.testing.assert_close(fused_next_token_logprobs(h, w, None, ids, filt=topk, chunk=4)[:, :-1],
                               unfused(h, w, None, ids, filt=topk))  # fmt: skip


def test_head_wrapper_switches_on_context() -> None:
    torch.manual_seed(3)
    head = torch.nn.Linear(8, 30, bias=False)
    h, ids = torch.randn(2, 6, 8), torch.randint(0, 30, (2, 6))
    plain = head(h)
    _wrap_head(head)
    torch.testing.assert_close(head(h), plain)  # no context: ordinary logits
    CTX.input_ids = ids
    try:
        out = head(h)
    finally:
        CTX.input_ids = None
    assert out.shape == (2, 6)
    torch.testing.assert_close(out[:, :-1], unfused(h, head.weight, None, ids))
    torch.testing.assert_close(head(h), plain)


def test_reply_only_mask_matches_masked_unfused() -> None:
    """Only reply positions are projected: equal values there, 0 elsewhere, and the same gradients for a masked loss."""
    torch.manual_seed(4)
    B, S, H, V = 3, 19, 12, 61
    ids = torch.randint(0, V, (B, S))
    mask = torch.zeros(B, S - 1, dtype=torch.bool)
    mask[0, 5:12] = True
    mask[1, 2:18] = True  # row 2: nothing scored
    h0, w0 = torch.randn(B, S, H), torch.randn(V, H)
    h1, h2 = h0.clone().requires_grad_(True), h0.clone().requires_grad_(True)
    w1, w2 = w0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    ours = fused_next_token_logprobs(h1, w1, None, ids, chunk=4, mask=mask)
    ref = unfused(h2, w2, None, ids)
    torch.testing.assert_close(ours[:, :-1][mask], ref[mask])
    assert torch.all(ours[:, :-1][~mask] == 0) and torch.all(ours[:, -1] == 0)
    wgt = torch.randn(B, S - 1) * mask
    (ours[:, :-1] * wgt).sum().backward()
    (ref * wgt).sum().backward()
    torch.testing.assert_close(h1.grad, h2.grad)
    torch.testing.assert_close(w1.grad, w2.grad)


def test_reply_mask_from_token_mask() -> None:
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.fused_lm_head import _reply_mask

    ids = torch.zeros(2, 6, dtype=torch.long)
    tm = torch.tensor([[0, 0, 1, 1, 0, 0, 0], [0, 1, 1, 1, 1, 1, 0]])  # longer than the micro-batch: trimmed
    m = _reply_mask({"token_mask": tm}, ids)
    assert m.tolist() == [[False, True, True, False, False], [True, True, True, True, True]]
    assert _reply_mask({}, ids) is None


def test_empty_bias_placeholder_is_ignored() -> None:
    """Transformer Engine linears without a bias hold an empty tensor in .bias: it must not reach F.linear."""
    torch.manual_seed(5)
    head = torch.nn.Linear(8, 30, bias=False)
    head.bias = torch.nn.Parameter(torch.empty(0), requires_grad=False)  # TE-style placeholder
    _wrap_head(head)
    h, ids = torch.randn(2, 6, 8), torch.randint(0, 30, (2, 6))
    CTX.input_ids = ids
    try:
        out = head(h)
    finally:
        CTX.input_ids = None
    torch.testing.assert_close(out[:, :-1], unfused(h, head.weight, None, ids))


class _CappedModel(torch.nn.Module):
    """Gemma-style: the model soft-caps after lm_head, reading the cap from its config at call time."""

    def __init__(self, bypass_head: bool) -> None:
        super().__init__()
        self.lm_head = torch.nn.Linear(8, 30, bias=False)
        self.config = type("Cfg", (), {"final_logit_softcapping": 2.0})()
        self.bypass_head = bypass_head

    def forward(self, h):
        logits = F.linear(h, self.lm_head.weight) if self.bypass_head else self.lm_head(h)
        cap = self.config.final_logit_softcapping
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return logits


@pytest.mark.parametrize("bypass_head", [False, True])
def test_softcap_applied_exactly_once(bypass_head) -> None:
    """Override fires: cap inside the chunks, model cap off. Override misses: model caps its logits as usual."""
    torch.manual_seed(5)
    m = _CappedModel(bypass_head)
    with torch.no_grad():
        m.lm_head.weight.mul_(4.0)  # logits well beyond the cap, so a missing or double cap would show
    h, ids = torch.randn(2, 6, 8), torch.randint(0, 30, (2, 6))
    _wrap_head(m.lm_head)
    hits = CTX.hits
    CTX.input_ids, CTX.softcap, CTX.text_config = ids, 2.0, m.config
    try:
        out = m(h)
    finally:
        CTX.input_ids = CTX.softcap = CTX.text_config = None
        m.config.final_logit_softcapping = 2.0
    ref = unfused(h, m.lm_head.weight, None, ids, softcap=2.0)
    if bypass_head:
        assert CTX.hits == hits and out.dim() == 3  # full logits for the chunked fallback
        lp = torch.log_softmax(out[:, :-1].float(), -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(lp, ref)
    else:
        assert CTX.hits == hits + 1
        torch.testing.assert_close(out[:, :-1], ref)
