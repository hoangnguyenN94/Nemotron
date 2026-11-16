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

"""Generate-mode labelling of ``data_prep/self_harvest`` (``labels.py``), without vLLM."""

from __future__ import annotations

import json

import pytest

from nemotron.steps.data_prep.self_harvest import harvest
from nemotron.steps.data_prep.self_harvest.labels import label_samples, select_label
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.scoring import extract_final
from tests.steps.rl.nemo_rl.anchored_rlvr.reference import needs_reference, run_reference


def smp(post: str, finished: bool = True, trace: str = "t") -> dict:
    return {"trace": trace, "post": post, "finished": finished}


def fin(text: str):
    return extract_final(text)


def test_select_label_verified_uses_the_first_matching_sample() -> None:
    finals = [fin("\\boxed{7}"), fin("so \\boxed{ 12 }"), None, fin("<answer>12.</answer>")]
    lab = select_label(finals, "12", 0.75)
    assert lab.source == "verified" and lab.keep == [1, 3]
    assert lab.span == "\\boxed{ 12 }" and lab.value == "12"  # the sample's own span, not the reference
    assert lab.correct == [False, True, False, True]
    assert lab.agreement == pytest.approx(2 / 3) and lab.majority_matches_reference is True


def test_select_label_majority_without_reference() -> None:
    finals = [fin("\\boxed{(B)}"), fin("\\boxed{B}"), fin("\\boxed{b}"), fin("\\boxed{C}")]
    lab = select_label(finals, None, 0.75)
    assert lab.source == "majority" and lab.keep == [0, 1, 2] and lab.value == "(B)"
    assert lab.correct == [None] * 4 and lab.majority_matches_reference is None
    assert select_label(finals, None, 0.8).source is None  # 3/4 < 0.8


def test_select_label_reference_mismatch_and_none() -> None:
    finals = [fin("\\boxed{5}"), fin("\\boxed{5}"), fin("\\boxed{5}"), None]
    lab = select_label(finals, "6", 0.75)
    assert lab.source == "majority_ref_mismatch" and lab.keep == [0, 1, 2] and lab.majority_matches_reference is False
    lab = select_label([fin("\\boxed{1}"), fin("\\boxed{2}"), fin("\\boxed{3}"), fin("\\boxed{1}")], "6", 0.75)
    assert lab.source is None and lab.keep == [] and lab.span is None and lab.agreement == 0.5
    lab = select_label([None, None], None, 0.75)
    assert lab.source is None and lab.agreement == 0.0


def test_label_samples_ignores_unfinished_samples() -> None:
    samples = [smp("\\boxed{4}", finished=False), smp("\\boxed{3}"), smp("\\boxed{3}"), smp("")]
    lab = label_samples(None, samples, 0.75)
    assert lab.source == "majority" and lab.keep == [1, 2] and lab.agreement == 1.0
    lab = label_samples("4", samples, 0.75)  # the only "4" is unfinished: majority 3 disagrees with the reference
    assert lab.source == "majority_ref_mismatch"


def test_label_samples_toolcall_rows() -> None:
    ref = "toolcall:" + json.dumps(
        {"type": "function_call", "name": "lookup", "arguments": json.dumps({"order": "X1"})}
    )
    good = "<tool_call>\n<function=lookup>\n<parameter=order>\nX1\n</parameter>\n</function>\n</tool_call>"
    bad = good.replace("X1", "Y9")
    lab = label_samples(ref, [smp(bad), smp(good), smp(good, finished=False), smp(good)])
    assert lab.source == "verified" and lab.keep == [1, 3] and lab.value == ref and lab.span is None
    assert lab.correct == [False, True, False, True] and lab.agreement == 0.5
    assert label_samples(ref, [smp(bad)]).source is None
    msg = "toolcall:" + json.dumps({"type": "message", "content": "Which order?"})
    assert label_samples(msg, [smp("Could you tell me the order id?"), smp(good)]).keep == [0]


def test_label_samples_code_rows() -> None:
    ref = "code:" + json.dumps({"kind": "stdio", "inputs": ["2\n", "5\n"], "outputs": ["4\n", "10\n"]})
    ok = "```python\nprint(int(input()) * 2)\n```"
    wrong = "```python\nprint(int(input()) + 2)\n```"
    lab = label_samples(ref, [smp(wrong), smp(ok)])
    assert lab.source == "verified" and lab.keep == [1] and lab.value == ref


def test_label_samples_ifeval_rows() -> None:
    pytest.importorskip("lm_eval")
    pytest.importorskip("langdetect")
    doc = {"key": 1, "prompt": "Write.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    ref = "ifeval:" + json.dumps(doc)
    lab = label_samples(ref, [smp("a, b"), smp("a b")])
    assert lab.source == "verified" and lab.keep == [1]


def test_harvest_record_assembles_samples_finals_and_label() -> None:
    prompt = {"id": "p:1", "domain": "math/x", "messages": [{"role": "user", "content": "q"}], "reference": "3"}
    rec = harvest.harvest_record(
        prompt, [smp("\\boxed{3}"), smp("x \\boxed{4}"), smp("\\boxed{3}", finished=False)], 0.75
    )
    assert rec["id"] == "p:1" and rec["reference"] == "3"
    assert [s["final"] for s in rec["samples"]] == ["3", "4", None]
    assert rec["samples"][1]["final_span"] == "\\boxed{4}" and rec["samples"][0]["final_kind"] == "boxed"
    assert rec["label"] == {
        "span": "\\boxed{3}",
        "value": "3",
        "source": "verified",
        "agreement": 0.5,
        "keep": [0],
        "correct": [True, False, False],
        "majority_matches_reference": True,
    }


def test_sample_record() -> None:
    def decode(ids):
        return "".join(chr(i) for i in ids)

    close, eot = 1, 2
    gen = [ord(c) for c in "think"] + [close] + [ord(c) for c in "ans"] + [eot]
    rec = harvest.sample_record(gen, decode, thinking=True, close_id=close, eot_id=eot, finish_reason="stop")
    assert rec == {"trace": "think", "post": "ans", "finished": True, "tokens": len(gen), "finish_reason": "stop"}
    rec = harvest.sample_record(gen[:5], decode, thinking=True, close_id=close, eot_id=eot, finish_reason="length")
    assert rec["trace"] == "think" and rec["post"] == "" and not rec["finished"]
    rec = harvest.sample_record(
        [ord("x"), eot], decode, thinking=False, close_id=close, eot_id=eot, finish_reason="stop"
    )
    assert rec["trace"] == "" and rec["post"] == "x" and rec["finished"]


REFERENCE_SCRIPT = """
from nemotron.recipes.latent.stage0_teacher.answers import extract_final, select_label
result = []
for finals, ref, m in payload:
    lab = select_label([None if f is None else extract_final(f) for f in finals], ref, m)
    result.append(lab.to_dict())
"""


@needs_reference
def test_select_label_matches_reference() -> None:
    cases = [
        (["\\boxed{7}", "\\boxed{12}", None, "<answer>12</answer>"], "12", 0.75),
        (["\\boxed{(B)}", "\\boxed{B}", "\\boxed{b}", "\\boxed{C}"], None, 0.75),
        (["\\boxed{(B)}", "\\boxed{B}", "\\boxed{b}", "\\boxed{C}"], None, 0.8),
        (["\\boxed{5}", "\\boxed{5}", "\\boxed{5}", None], "6", 0.75),
        (["\\boxed{1}", "\\boxed{2}", "\\boxed{3}", "\\boxed{1}"], "6", 0.75),
        (["\\boxed{\\frac{1}{2}}", "\\boxed{0.5}", "```json\n[1, 2]\n```", "\\boxed{[1,2]}"], "[1, 2]", 0.5),
        ([None, None], None, 0.75),
    ]
    ref = run_reference(REFERENCE_SCRIPT, cases)
    ours = [select_label([None if f is None else fin(f) for f in finals], r, m).to_dict() for finals, r, m in cases]
    assert ours == ref


CHECKED_SCRIPT = """
from nemotron.recipes.latent.stage0_teacher.harvest_api import code_label, toolcall_label
result = [(toolcall_label if r.startswith("toolcall:") else code_label)(r, s).to_dict() for r, s in payload]
"""


@needs_reference
def test_checked_labels_match_reference() -> None:
    call = "toolcall:" + json.dumps({"type": "function_call", "name": "f", "arguments": json.dumps({"a": "b c"})})
    reply = "<tool_call>\n<function=f>\n<parameter=a>\nb c\n</parameter>\n</function>\n</tool_call>"
    code = "code:" + json.dumps({"kind": "stdio", "inputs": ["1\n"], "outputs": ["1\n"]})
    cases = [
        (call, [smp(reply), smp(reply, finished=False), smp("no call"), smp("")]),
        ("toolcall:" + json.dumps({"type": "message", "content": "x"}), [smp("ok"), smp(reply)]),
        (code, [smp("```python\nprint(input())\n```"), smp("```python\nprint(2)\n```")]),
    ]
    ref = run_reference(CHECKED_SCRIPT, cases)
    assert [label_samples(r, s).to_dict() for r, s in cases] == ref
