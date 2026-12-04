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

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/nemotron/steps/data_prep/mr_data_synthesize"))

from native_reasoning.data.hi_vi import (
    english_ready,
    localize_answer_label,
    pack_hi_row,
    repair_prompt,
    translate_english_row,
    translate_field,
)
from native_reasoning.data.translate import EndpointTranslator
from native_reasoning.eval.endpoint import Completion, normalize_model_url


def _completion(text: str, *, reasoning: str = "") -> Completion:
    message = {"role": "assistant", "content": text}
    if reasoning:
        message["reasoning_content"] = reasoning
    return Completion(
        text=text,
        n_tokens=4,
        finish_reason="stop",
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        raw={"choices": [{"message": message, "finish_reason": "stop"}]},
    )


class Scripted:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.endpoint = normalize_model_url("http://127.0.0.1:8000/v1")
        self.model_name = "deepseek-ai/DeepSeek-V4.1-Flash"

    def complete(self, messages, **kwargs):
        self.prompts.append(messages[-1]["content"])
        return _completion(self.replies.pop(0))


def test_pack_keeps_english_reasoning_and_hindi_turns():
    row = pack_hi_row(
        {
            "uuid": "abc",
            "metadata": {
                "domain": "stem",
                "language": "hi",
                "license": "cc-by-4.0",
                "source category": "GPQA synthetics",
            },
            "messages": [
                {"role": "user", "content": "प्रश्न"},
                {"role": "assistant", "content": "उत्तर: G", "reasoning_content": "The question asks: quartz or PZT?"},
            ],
        }
    )
    assert row is not None
    assert row["hi_input"] == "प्रश्न"
    assert row["hi_output"] == "उत्तर: G"
    assert row["original_thinking"] == "The question asks: quartz or PZT?"
    assert row["original_question"] == ""
    assert english_ready(row) is False


def test_post_edit_repairs_a_dropped_number():
    client = Scripted(["Giá trị là năm đó.", "Giá trị là 1994 và 7."])
    translator = EndpointTranslator(client, model=client.model_name, temperature=0, max_tokens=256)
    translated, edited = translate_field(
        translator,
        "The value is 1994 and 7.",
        kind="question",
        language="Vietnamese",
    )
    assert edited is True
    assert translated == "Giá trị là 1994 và 7."
    assert "failed these checks: numbers" in client.prompts[1]
    assert "1994" in repair_prompt("question", "The value is 1994 and 7.", "x", ["numbers"], "Vietnamese")


def test_thinking_option_audit_ignores_repeated_letter_order():
    client = Scripted(["A) đúng.\n\nH. hydro là +1.\n\nB) sai."])
    translator = EndpointTranslator(client, model=client.model_name, temperature=0, max_tokens=256)
    source = "A) yes.\n\nH. hydrogen is +1.\n\nH. again.\n\nB) no."
    translated, edited = translate_field(translator, source, kind="think", language="Vietnamese")
    assert edited is False
    assert "A)" in translated and "B)" in translated


def test_answer_label_follows_the_hindi_cue():
    client = Scripted(
        [
            "Dòng cuối phải có định dạng: 'Answer: A/B/C/D' (ví dụ: 'Answer: A').",
            "Vậy chọn B.\nTrả lời: B",
            "Answer: \\boxed{B}",
        ]
    )
    translator = EndpointTranslator(client, model=client.model_name, temperature=0, max_tokens=256)
    row = translate_english_row(
        translator,
        {
            "id": "cue",
            "original_question": "The last line should use 'Answer: A/B/C/D'.",
            "original_thinking": "Choose B.\nAnswer: B",
            "original_output": "Answer: \\boxed{B}",
        },
    )
    assert "Đáp án: A/B/C/D" in row["question"]
    assert "Answer:" not in row["question"]
    assert row["thinking"].endswith("Đáp án: B")
    assert row["output"] == "Đáp án: \\boxed{B}"
    assert "Đáp án:" in client.prompts[0]
    assert localize_answer_label("उत्तर stays. Answer: G") == "उत्तर stays. Đáp án: G"


def test_translate_row_keeps_hindi_reference_fields():
    client = Scripted(
        [
            "Vật liệu nào có tính áp điện?",
            "Thạch anh là áp điện tự nhiên. PZT được dùng trong cảm biến. Đáp án là G.",
            "Đáp án: G",
        ]
    )
    translator = EndpointTranslator(client, model=client.model_name, temperature=0, max_tokens=256)
    source = {
        "id": "abc",
        "hi_input": "प्रश्न",
        "hi_output": "उत्तर: G",
        "original_question": "Which material is piezoelectric? G) PZT",
        "original_thinking": "Quartz is piezoelectric. PZT is used in sensors. Answer G.",
        "original_output": "Answer: G",
    }
    row = translate_english_row(translator, source)
    assert row["question"].startswith("Vật liệu")
    assert row["output"] == "Đáp án: G"
    assert row["hi_output"] == "उत्तर: G"
    assert row["post_edit_question"] is False
    assert row["language_code"] == "vi"
