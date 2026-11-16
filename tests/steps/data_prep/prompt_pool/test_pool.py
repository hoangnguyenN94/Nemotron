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

"""Pool build: decontamination, dedup, determinism, outputs and configs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemotron.steps._runners.nemo_rl import load_nemo_rl_step_config
from nemotron.steps.data_prep.prompt_pool import pool
from tests.steps.data_prep.prompt_pool import fixtures

STEP_DIR = Path(pool.__file__).parent


def test_decontaminator_ngrams_short_items_and_boilerplate() -> None:
    q = "a train leaves the station at nine and travels sixty miles per hour toward the coast city"
    boiler = "please reason step by step and put your final answer within the boxed command now ok"
    d = pool.Decontaminator([q, "What is 2+2?", boiler + " one", boiler + " two", boiler + " three"], n=13)
    assert d.contaminated("Riddle: " + q.upper() + "!")
    assert not d.contaminated(" ".join(q.split()[:12]))  # 12 shared words: below the n-gram
    assert d.contaminated("what is 2 + 2")  # short eval item: whole-text match
    assert not d.contaminated("what is 2 + 2 and 3")
    assert not d.contaminated("Solve x. " + boiler)  # template n-grams (in 3+ eval items) are ignored


def test_build_pool_dedups_decontaminates_and_is_deterministic(tmp_path, monkeypatch) -> None:
    store = fixtures.make_store(tmp_path)
    fixtures.install(monkeypatch, store)
    cfg = fixtures.pool_config(store)
    first, s1 = pool.build_pool(cfg, texts=[])
    again, s2 = pool.build_pool(cfg, texts=[])
    assert first == again and s1 == s2
    assert len({r["id"] for r in first}) == len(first) == s1["total"]
    assert s1["dropped"] == {"tool/fc:duplicate": 2}  # toolpivot fc rows also sampled by toolpivot_grounded
    assert all("decon_text" not in r and "dedup_text" not in r for r in first)
    other, _ = pool.build_pool({**cfg, "seed": 1}, texts=[])
    assert [r["id"] for r in other] != [r["id"] for r in first]
    # an eval text sharing 13 words with a prompt drops it (instruction-following rows: task text only)
    victim = next(r for r in first if r["source"] == "gsm8k")
    ifm = next(r for r in first if r["source"] == "ifmulti")
    texts = [victim["messages"][-1]["content"], "Do not use any commas."]
    ours, summary = pool.build_pool(cfg, texts=texts)
    assert victim["id"] not in {r["id"] for r in ours} and summary["dropped"]["math/gsm8k:eval_overlap"] == 1
    assert ifm["id"] in {r["id"] for r in ours}
    assert summary["available"]["nv_rgym"] == 60


def test_unknown_source_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown prompt source"):
        pool.build_pool({"sources": {"chat": {"per_category": 1}}}, texts=[])


def test_eval_texts_bench_globs(tmp_path, monkeypatch) -> None:
    store = {"files": {}, "repos": {}}
    for key, rows in {
        "openai/gsm8k|main/test-00000-of-00001.parquet": [{"question": "q1"}],
        "HuggingFaceH4/MATH-500|test.jsonl": [{"problem": "p1"}],
        "IFM/guru-RL-92k|offline_eval/stem__gpqa_diamond_198.parquet": [
            {"prompt": [{"role": "user", "content": "g1"}]}
        ],
        "google/IFEval|ifeval_input_data.jsonl": [{"prompt": "i1"}],
    }.items():
        store["files"][key] = fixtures._jsonl(tmp_path / (str(abs(hash(key))) + ".jsonl"), rows)
    fixtures.install(monkeypatch, store)
    (tmp_path / "b" / "c").mkdir(parents=True)
    (tmp_path / "b" / "c" / "tasks.json").write_text(json.dumps({"a": ["z" * 60, "short"], "b": {"c": "w" * 80}}))
    texts = pool.eval_texts({"bench_files": [str(tmp_path / "b" / "**" / "tasks.json"), None]})
    assert texts == ["q1", "p1", "g1", "i1", "z" * 60, "w" * 80]


def test_step_run_writes_pool_and_summary(tmp_path, monkeypatch) -> None:
    import importlib.util

    store = fixtures.make_store(tmp_path)
    fixtures.install(monkeypatch, store)
    monkeypatch.setattr(pool, "eval_texts", lambda cfg: [])
    spec = importlib.util.spec_from_file_location("_prompt_pool_step", STEP_DIR / "step.py")
    step = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step)
    cfg = {**fixtures.pool_config(store), "output_dir": str(tmp_path / "out")}
    summary = step.run(cfg)
    lines = (tmp_path / "out" / "prompts.jsonl").read_text().splitlines()
    assert len(lines) == summary["total"]
    assert json.loads((tmp_path / "out" / "summary.json").read_text()) == summary
    assert {"available", "by_source", "dropped"} <= set(summary)


@pytest.mark.parametrize("name", ["default", "nemotron_rl_blend"])
def test_configs_resolve_to_known_loaders(name: str, monkeypatch) -> None:
    monkeypatch.delenv("PROMPT_POOL_TAU2_TASKS", raising=False)
    cfg = OmegaConf.to_container(load_nemo_rl_step_config(STEP_DIR / "config" / f"{name}.yaml"), resolve=True)
    assert set(cfg["sources"]) <= set(pool.LOADERS) and cfg["seed"] == 0 and cfg["output_dir"]
    assert "chat" not in cfg["sources"]


def test_nemotron_rl_blend_config() -> None:
    cfg = OmegaConf.to_container(OmegaConf.load(STEP_DIR / "config" / "nemotron_rl_blend.yaml"))
    src = cfg["sources"]
    assert list(src) == [
        "nv_math",
        "nv_mcqa",
        "nv_if",
        "nv_rgym",
        "nv_code",
        "toolpivot_grounded",
        "nemotron_agentic",
        "when2call",
    ]
    counts = [f["count"] for f in src["nv_math"]["files"].values()] + [
        src[k]["count"] for k in ("nv_mcqa", "nv_if", "nv_rgym", "nv_code", "nemotron_agentic", "when2call")
    ]
    counts += [f["count"] for f in src["toolpivot_grounded"]["files"].values()]
    # sources thinned by decontamination ask for more than their share, so the requested total is above the ~30k pool
    assert 30000 <= sum(counts) <= 34000
