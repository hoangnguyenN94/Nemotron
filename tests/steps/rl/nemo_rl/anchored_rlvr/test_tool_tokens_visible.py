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

"""Tool calls must survive the text NeMo-RL hands environments (``decode(..., skip_special_tokens=True)``).

Runs against each family's real tokenizer when it is available offline (HF cache); skipped otherwise."""

from __future__ import annotations

import os

import pytest

transformers = pytest.importorskip("transformers")

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import processor as P  # noqa: E402
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import parse_calls  # noqa: E402

MODELS = {
    "gemma4": "google/gemma-4-26B-A4B-it",
    "qwen3_5": "Qwen/Qwen3.6-35B-A3B",
    "nemotron_h": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
}


def _tokenizer(model_id: str):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return transformers.AutoTokenizer.from_pretrained(model_id)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{model_id} tokenizer not available offline")


@pytest.mark.parametrize("family", sorted(MODELS))
def test_tool_call_parses_after_environment_decode(family: str) -> None:
    tok = _tokenizer(MODELS[family])
    P.show_tokens(tok, family)  # raises if a rendered tool call does not parse back
    msgs = [{"role": "user", "content": "Where is order A1?"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                "name": "get_order", "arguments": {"order_id": "A1"}}}]}]  # fmt: skip
    text = tok.apply_chat_template(msgs, tools=[P.PROBE_TOOL], tokenize=False)
    seen = tok.decode(tok(text, add_special_tokens=False)["input_ids"], skip_special_tokens=True)
    calls = [c for c in parse_calls(seen) if c["name"] == "get_order"]
    assert calls and calls[0]["arguments"] == {"order_id": "A1"}


def test_gemma_tool_call_is_unreadable_without_the_fix() -> None:
    """Failure mode: with Gemma 4's tool-call tokens hidden, a call decodes to bare ``call:name{...}``."""
    tok = _tokenizer(MODELS["gemma4"])
    msgs = [{"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                "name": "get_order", "arguments": {"order_id": "A1"}}}]}]  # fmt: skip
    text = tok.apply_chat_template(msgs, tools=[P.PROBE_TOOL], tokenize=False)
    seen = tok.decode(tok(text, add_special_tokens=False)["input_ids"], skip_special_tokens=True)
    assert "call:get_order" in seen and not parse_calls(seen)
