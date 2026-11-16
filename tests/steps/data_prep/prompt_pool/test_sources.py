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

"""Prompt-pool loaders on the tiny synthetic repos of ``fixtures`` (no downloads)."""

from __future__ import annotations

import json

import pytest

from nemotron.steps.data_prep.prompt_pool import common, nv_sources, sources
from tests.steps.data_prep.prompt_pool import fixtures


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = fixtures.make_store(tmp_path)
    fixtures.install(monkeypatch, s)
    common.AVAILABLE.clear()
    return s


def _check_record(rec, source=None):
    assert set(rec) >= {"id", "source", "domain", "messages", "reference", "meta"}
    assert rec["id"].startswith(rec["source"] + ":")
    if source:
        assert rec["source"] == source


def test_nv_math_filters_prose_long_and_duplicate_answers(store) -> None:
    recs = nv_sources.load_nv_math(
        {"files": {"omr": {"count": 100}, "acereason": {"count": 100, "max_answer_chars": 40}}}, 0
    )
    omr = [r for r in recs if r["source"] == "nv_math_omr"]
    assert omr and all(r["messages"][0]["content"].endswith(common.BOXED_SUFFIX) for r in omr)
    assert all(r["reference"] != "this answer is plainly prose text" for r in omr)
    questions = [r["messages"][0]["content"] for r in omr]
    assert len(questions) == len(set(questions))  # duplicate questions dropped
    assert all(len(r["reference"]) <= 40 for r in recs)
    assert common.AVAILABLE["nv_math:omr"] == len(omr) and common.AVAILABLE["nv_math:acereason"] == 24


def test_nv_mcqa_renders_options_and_pass_rate_band(store) -> None:
    recs = nv_sources.load_nv_mcqa({"count": 100, "pass_rate": [0.0, 0.5]}, 0)
    assert recs
    for r in recs:
        _check_record(r, "nv_mcqa")
        text = r["messages"][0]["content"]
        assert text.endswith(common.MCQ_BOXED_SUFFIX) and "\nA. first\nB. second\nC. third\nD. fourth" in text
        assert not text.lower().startswith("answer the following")
        assert r["meta"]["pass_rate"] is None or r["meta"]["pass_rate"] <= 0.5
        assert r["decon_text"] and r["reference"] in "ABCD"


def test_nv_if_keeps_checkable_english_constraints(store) -> None:
    recs = nv_sources.load_nv_if({"count": 100, "max_constraints": 2}, 0)
    assert recs and common.AVAILABLE["nv_if"] == len(recs)
    for r in recs:
        doc = json.loads(r["reference"][len(common.IFEVAL_PREFIX) :])
        assert set(doc["instruction_id_list"]) <= common.IFEVAL_IDS and len(doc["instruction_id_list"]) <= 2
        assert all(None not in kw.values() for kw in doc["kwargs"])
        assert r["domain"] == f"if/{len(doc['instruction_id_list'])}" and common._ascii_share(doc["prompt"]) >= 0.98


def test_nv_rgym_caps_rows_per_task(store) -> None:
    recs = nv_sources.load_nv_rgym({"count": 100, "per_task": 5}, 0)
    by_task = {}
    for r in recs:
        by_task[r["domain"]] = by_task.get(r["domain"], 0) + 1
    assert by_task == {f"logic/task{i}": 5 for i in range(4)}
    assert common.AVAILABLE["nv_rgym:tasks"] == 4


def test_nv_code_stdio_reference(store) -> None:
    recs = nv_sources.load_nv_code({"count": 100, "min_tests": 3}, 0)
    assert recs
    for r in recs:
        ref = json.loads(r["reference"][len("code:") :])
        assert ref["kind"] == "stdio" and len(ref["inputs"]) >= 3 and len(ref["inputs"]) == len(ref["outputs"])
    assert {r["domain"] for r in recs} == {"code/cf", "code/cc"}


def test_toolpivot_drops_bench_domains_and_tools_and_balances_calls(store) -> None:
    recs = sources.load_toolpivot({"files": {"conv": {"count": 9, "per_group": 50, "call_share": 2 / 3}}}, 0)
    assert len(recs) == 9
    assert all(r["meta"]["group"] != "Airline Desk" for r in recs)
    for r in recs:
        names = {t["function"]["name"] for t in r["tools"]}
        assert len(names & sources.BENCH_TOOLS) < 2
        assert r["reference"].startswith("toolcall:") and r["messages"][-1]["role"] != "assistant"
        assert r["decon_text"] and r["dedup_text"]
    assert sum(r["meta"]["expected_kind"] == "call" for r in recs) == 6
    # all candidates when count exceeds them (rows offering two benchmark tools dropped)
    recs = sources.load_toolpivot({"files": {"fc": {"count": 1000, "per_group": 1000}}}, 0)
    assert len(recs) == common.AVAILABLE["toolpivot:fc:call"] + common.AVAILABLE["toolpivot:fc:message"] == 80 - 5


def test_policy_domain() -> None:
    assert sources.policy_domain("intro <policy>\n# Senior Comfort Care Agent Policy\nrules") == "Senior Comfort Care"
    assert sources.policy_domain("**Pet Hotel Policies**\n...") == "Pet Hotel"
    assert sources.policy_domain("") == "?"


def test_grounded_filter() -> None:
    call = {"function": {"arguments": json.dumps({"order": "X001", "flags": [True, None], "n": 3, "note": " "})}}
    assert sources.grounded(call, "please check order x001, I need 3")
    assert not sources.grounded(call, "please check order X002, I need 3")
    assert not sources.grounded({"function": {"arguments": "{not json"}}, "anything")
    assert sources.grounded({"function": {"arguments": {}}}, "")


def test_toolpivot_grounded_keeps_grounded_calls_only(store) -> None:
    recs = nv_sources.load_toolpivot_grounded(
        {"oversample": 3, "files": {"fc": {"count": 1000, "per_group": 1000}}}, 0
    )
    assert recs
    for r in recs:
        exp = json.loads(r["reference"][len("toolcall:") :])
        if exp["type"] == "function_call":
            assert json.loads(exp["arguments"])["order"].lower() in json.dumps(r["messages"]).lower()
    avail = common.AVAILABLE
    assert avail["toolpivot_grounded:fc:grounded"] == len(recs) < avail["toolpivot_grounded:fc:candidates"]


def test_nemotron_agentic_steps(store) -> None:
    cfg = {"count": 1000, "steps_per_dialog": 3, "call_share": 0.5, "tau2_tools_file": store["tau2_tools"]}
    recs = sources.load_nemotron_agentic(cfg, 0)
    assert recs and all(r["id"].split(":")[1] not in {f"u{i}" for i in range(9, 30, 10)} for r in recs)
    for r in recs:
        assert all("reasoning_content" not in m for m in r["messages"])
        exp = json.loads(r["reference"][len("toolcall:") :])
        if r["meta"]["expected_kind"] == "call":
            args = json.loads(exp["arguments"])
            assert all(str(v).lower() in json.dumps(r["messages"]).lower() for v in args.values())  # grounded
    # an ungrounded first call ("NOPE") is never a step
    assert not any('"NOPE"' in r["reference"] for r in recs)


def test_when2call_types_and_balance(store) -> None:
    recs = sources.load_when2call({"count": 10, "call_share": 0.5}, 0)
    assert len(recs) == 10 and sum(r["meta"]["expected_kind"] == "call" for r in recs) == 5
    params = recs[0]["tools"][0]["function"]["parameters"]
    assert params["type"] == "object" and params["properties"]["city"]["type"] == "string"
    assert not any("missing_tool" in r["reference"] for r in recs)


def test_public_loaders(store) -> None:
    gsm = sources.load_gsm8k({"count": 5}, 0)
    assert len(gsm) == 5 and all(r["reference"] == str(int(r["id"].split(":")[1]) * 2) for r in gsm)
    guru = sources.load_guru(
        {
            "files": {
                "math__combined_54.4k": {"count": 100, "max_pass_rate": 0.5},
                "codegen__leetcode2k_1.3k": {"count": 100},
            }
        },
        0,
    )
    assert all(r["meta"]["qwen3_30b_pass_rate"] <= 0.5 for r in guru if r["domain"] == "math/combined")
    code = [r for r in guru if r["domain"] == "codegen/leetcode2k"]
    assert code and all(r["reference"].startswith("code:") for r in code)  # fn_name rows dropped
    web = sources.load_webinstruct({"per_category": 100, "exclude_answer_types": ["Other"]}, 0)
    assert web and all(r["meta"]["answer_type"] == "Float" for r in web)
    ifm = sources.load_ifmulti({"count": 100, "max_constraints": 2}, 0)
    assert ifm and all("Do not use any commas." not in r["decon_text"] for r in ifm)
    extra = sources.load_ifmulti({"count": 100, "exclude_prior": 10}, 0)
    assert len(extra) == len(ifm) - 10 and not {r["id"] for r in extra} & {
        r["id"] for r in sources.load_ifmulti({"count": 10}, 0)
    }
    areal = sources.load_areal_tau2({"count": 100, "tools_file": store["tau2_tools"]}, 0)
    assert areal and {r["domain"] for r in areal} <= {"tool/areal_airline", "tool/areal_retail", "tool/areal_telecom"}
    for r in areal:
        assert all(m["role"] != "user" or m["content"] for m in r["messages"])  # user device calls dropped


def test_sample_is_deterministic() -> None:
    rows = list(range(100))
    assert common._sample(rows, 10, 0, "k") == common._sample(rows, 10, 0, "k")
    assert common._sample(rows, 10, 0, "k") != common._sample(rows, 10, 1, "k")
    assert common._sample(rows, 10, 0, "k") != common._sample(rows, 10, 0, "other")
    assert common._sample(rows, 200, 0, "k") == rows
