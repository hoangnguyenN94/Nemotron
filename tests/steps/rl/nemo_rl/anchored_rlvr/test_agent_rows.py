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

"""Tool-use and code rows (scoring, rendering) and reference-mode labels."""

import json

from nemotron.steps.data_prep.self_harvest import harvest
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import processor
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.scoring import score

CALL = 'toolcall:{"type": "function_call", "name": "get_order", "arguments": "{\\"order_id\\": \\"A1\\"}"}'
REPLY = "<tool_call>\n<function=get_order>\n<parameter=order_id>\nA1\n</parameter>\n</function>\n</tool_call>"
CODE = 'code:{"kind": "stdio", "inputs": ["2 3\\n"], "outputs": ["5\\n"]}'


def test_toolcall_rows_score_the_action() -> None:
    assert score({"label": CALL}, REPLY)["acc"] == 1
    assert score({"label": CALL}, REPLY.replace("A1", "B2"))["acc"] == 0


def test_code_rows_run_the_tests() -> None:
    good = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    assert score({"label": CODE}, good)["acc"] == 1
    assert score({"label": CODE}, good.replace("a + b", "a * b"))["acc"] == 0


def test_reference_label_forms() -> None:
    assert harvest.reference_label({"label": {"source": "verified", "value": "7"}, "reference": "07"}) == "7"
    assert harvest.reference_label({"label": {"source": "majority_ref_mismatch", "value": "9"}, "reference": "8"}) == "8"
    assert json.loads(harvest.reference_label({"label": {}, "reference": {"a": [1]}})) == {"a": [1]}
    assert harvest.reference_label({"label": None, "reference": '"output": 3'}) == '{"output": 3}'
    assert harvest.reference_label({"label": None, "reference": None}) is None


def test_tool_rows_keep_their_conversation() -> None:
    messages = [
        {"role": "user", "content": "where is A1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
                                                              "function": {"name": "f", "arguments": "{\"x\": 1}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "ok"},
    ]  # fmt: skip
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    row = dict(id="i", domain="tool/x", messages=messages, thinking="", label=CALL, L_off=3.0, g=0.5, tools=tools)
    rec = harvest.to_record(row)
    assert rec["chat_json"] and [m["role"] for m in rec["messages"]] == ["user", "assistant", "tool"]
    msgs, got_tools = processor.chat_of(rec)
    assert got_tools == tools
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == {"x": 1}  # mappings for the template
    plain = processor.chat_of({"messages": [{"role": "user", "content": "hi"}], "chat_json": ""})
    assert plain == ([{"role": "user", "content": "hi"}], None)
