# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""eval/mr_bfcl subset list, forced prefix, and sheet dry-run (no EvalScope)."""

from __future__ import annotations

import json
from pathlib import Path

from nemotron.steps.eval.mr_bfcl.protocol import (
    VI_FORCED_PREFIX,
    WEB_SEARCH,
    apply_forced_prefix,
    extract_subset_scores,
    forced_prefill,
    metrics_have_scores,
    patch_chat_create_kwargs,
    scoring_subsets,
    thinking_extra_body,
)
from nemotron.steps.eval.mr_bfcl.runtime import config_from_mapping, run_mr_bfcl, task_config_kwargs
from nemotron.steps.eval.mr_bfcl.step import load_step_config
from nemotron.steps.eval.mr_l2.constants import FORCED_OPENERS

STEP_DIR = Path(__file__).resolve().parents[3] / "src" / "nemotron" / "steps" / "eval" / "mr_bfcl"


def test_scoring_subsets_omit_web_search_without_key():
    with_web = scoring_subsets(include_web_search=True)
    without = scoring_subsets(include_web_search=False)
    assert all(name in with_web for name in WEB_SEARCH)
    assert all(name not in without for name in WEB_SEARCH)
    assert "simple_python" in without
    assert "memory_kv" in without
    assert "multi_turn_base" in without
    assert "live_relevance" in without


def test_forced_prefix_matches_vietnamese_opener():
    assert VI_FORCED_PREFIX == FORCED_OPENERS["vi"]
    assert VI_FORCED_PREFIX == "Đây là quá trình suy nghĩ để giải quyết vấn đề:"
    extra = thinking_extra_body()
    messages, extra = apply_forced_prefix(
        [{"role": "user", "content": "Call weather"}],
        extra,
        VI_FORCED_PREFIX,
    )
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"] == forced_prefill(VI_FORCED_PREFIX)
    assert extra["continue_final_message"] is True
    assert extra["add_generation_prompt"] is False


def test_forced_prefix_skips_existing_assistant():
    original = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "done"},
    ]
    messages, extra = apply_forced_prefix(original, {}, "prefix")
    assert messages == original
    assert "continue_final_message" not in extra


def test_patch_chat_create_drops_store_and_sets_sampling():
    patched = patch_chat_create_kwargs(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "store": False,
            "model": "nano",
        },
        extra_body=thinking_extra_body(),
        thinking_prefix=VI_FORCED_PREFIX,
        max_tokens=8192,
        top_p=0.95,
    )
    assert "store" not in patched
    assert patched["max_tokens"] == 8192
    assert patched["top_p"] == 0.95
    assert patched["messages"][-1]["role"] == "assistant"
    assert patched["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert patched["extra_body"]["continue_final_message"] is True


def test_metrics_have_scores_rejects_empty_evalscope_report():
    assert not metrics_have_scores({"overall_acc": None, "scores": {}})
    assert not metrics_have_scores({"overall_acc": 0.4, "scores": {}})
    assert metrics_have_scores({"overall_acc": 0.0, "scores": {"simple_python": {"acc": 0.0}}})


def test_extract_subset_scores_from_evalscope_table():
    payload = [
        {"Model": "nano", "Subset": "simple_python", "Num": 100, "Score": 0.8},
        {"subset": "OVERALL", "metrics": {"acc": 0.52}, "num": 210},
    ]
    scores = extract_subset_scores(payload)
    assert scores["simple_python"]["acc"] == 0.8
    assert scores["simple_python"]["n"] == 100
    assert scores["OVERALL"]["acc"] == 0.52
    assert scores["OVERALL"]["n"] == 210


def test_sheet_yaml_and_dry_run(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    loaded = load_step_config(STEP_DIR / "config" / "bfcl_vi.yaml")
    assert loaded["mode"] == "free"
    assert loaded["thinking"] is True
    assert loaded["temperature"] == 1.0
    assert loaded["top_p"] == 0.95
    assert loaded["max_tokens"] == 8192
    out = tmp_path / "bfcl"
    metrics = run_mr_bfcl(
        {
            "benchmark": "bfcl_vi",
            "mode": "free",
            "dry_run": True,
            "model_url": "http://127.0.0.1:8000/v1",
            "model_name": "dummy",
            "output_dir": str(out),
        },
        config_path=STEP_DIR / "config" / "bfcl_vi.yaml",
    )
    assert metrics["overall_acc"] is None
    assert metrics["dry_run"] is True
    assert metrics["max_tokens"] == 8192
    assert metrics["temperature"] == 1.0
    assert metrics["top_p"] == 0.95
    assert metrics["thinking"] is True
    assert metrics["thinking_prefix"] is None
    assert metrics["web_search"] is False
    assert "web_search_base" not in metrics["subsets"]
    assert "simple_python" in metrics["subsets"]
    plan = json.loads((out / "task.json").read_text(encoding="utf-8"))
    assert plan["overall_acc"] is None
    assert plan["mode"] == "free"


def test_forced_dry_run_uses_bfcl_prefix(tmp_path: Path):
    metrics = run_mr_bfcl(
        {
            "mode": "forced",
            "language": "vi",
            "dry_run": True,
            "subsets": "simple_python",
            "output_dir": str(tmp_path / "forced"),
        },
        config_path=STEP_DIR / "config" / "tiny.yaml",
    )
    assert metrics["thinking_prefix"] == VI_FORCED_PREFIX
    assert metrics["subsets"] == ["simple_python"]


def test_task_config_matches_sheet_job(tmp_path: Path):
    cfg = config_from_mapping(
        {
            "model_url": "http://127.0.0.1:8000/v1",
            "model_name": "nano",
            "mode": "free",
        }
    )
    subsets = scoring_subsets(include_web_search=False)
    kwargs = task_config_kwargs(
        cfg,
        subsets=subsets,
        extra_body=thinking_extra_body(),
        serpapi="",
        work_dir=tmp_path,
    )
    assert kwargs["datasets"] == ["bfcl_v4"]
    assert kwargs["eval_type"] == "openai_api"
    assert kwargs["generation_config"]["temperature"] == 1.0
    assert kwargs["generation_config"]["top_p"] == 0.95
    assert kwargs["generation_config"]["max_tokens"] == 8192
    assert kwargs["generation_config"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert kwargs["dataset_args"]["bfcl_v4"]["extra_params"]["is_fc_model"] is True
    assert "SERPAPI_API_KEY" not in kwargs["dataset_args"]["bfcl_v4"]["extra_params"]
    assert kwargs["eval_batch_size"] == 8
