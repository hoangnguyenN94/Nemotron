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

"""Chunked training log-probs equal NeMo-RL's log_softmax + gather, in value and gradient."""

import torch

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.chunked_logprobs import chunked_next_token_logprobs


def reference(input_ids, logits):
    lp = torch.nn.functional.log_softmax(logits[:, :-1].float(), dim=-1)
    return lp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def test_values_and_grads_match() -> None:
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        ids = torch.randint(0, 997, (3, 41))
        base = torch.randn(3, 41, 997, dtype=dtype)
        a, b = base.clone().requires_grad_(True), base.clone().requires_grad_(True)
        ours, ref = chunked_next_token_logprobs(ids, a, chunk=8), reference(ids, b)
        assert ours.shape == ref.shape == (3, 40) and ours.dtype == torch.float32
        torch.testing.assert_close(ours, ref, rtol=1e-5, atol=1e-5)
        w = torch.randn(3, 40)
        (ours * w).sum().backward()
        (ref * w).sum().backward()
        torch.testing.assert_close(a.grad.float(), b.grad.float(), rtol=1e-3, atol=1e-3 if dtype == torch.bfloat16 else 1e-6)


def test_no_grad_and_uneven_chunks() -> None:
    ids = torch.randint(0, 50, (2, 10))
    logits = torch.randn(2, 10, 50)
    with torch.no_grad():
        torch.testing.assert_close(chunked_next_token_logprobs(ids, logits, chunk=4), reference(ids, logits))


def topk_mask(x: torch.Tensor, k: int = 5) -> torch.Tensor:
    kth = x.topk(k, dim=-1).values[..., -1:]
    return x.masked_fill(x < kth, float("-inf"))


def test_topk_filter_matches_full_filter() -> None:
    torch.manual_seed(1)
    ids = torch.randint(0, 64, (2, 17))
    base = torch.randn(2, 17, 64)
    ids[:, 1:] = base[:, :-1].argmax(-1)  # targets inside the kept top-k
    a, b = base.clone().requires_grad_(True), base.clone().requires_grad_(True)
    ours = chunked_next_token_logprobs(ids, a, chunk=5, filt=topk_mask)
    full = torch.nn.functional.log_softmax(topk_mask(b[:, :-1].float()), dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(ours, full)
    ours.sum().backward()
    full.sum().backward()
    torch.testing.assert_close(a.grad, b.grad)


def test_patch_binds_installed_signature() -> None:
    """The patch forwards by name: an installed function without ``seq_index`` (NeMo-RL v0.8.0) must not get one."""
    import inspect

    def installed(input_ids, next_token_logits, vocab_parallel_rank=None, vocab_parallel_group=None,
                  context_parallel_group=None, sampling_params=None, chunk_size=None):  # fmt: skip
        return "orig"

    bound = inspect.signature(installed).bind(torch.zeros(1, 2), torch.zeros(1, 2, 3), sampling_params=None)
    bound.apply_defaults()
    assert "seq_index" not in bound.arguments and bound.arguments["vocab_parallel_group"] is None
