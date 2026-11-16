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

"""``data_prep/prompt_pool`` vs the reference implementation's pool builder on the synthetic repos of ``fixtures``.

The reference side runs in a subprocess (``run_reference``) with the same file / repo readers patched in; the pool
(ids, order, records), the drop counts and the eval texts must be identical.
"""

from __future__ import annotations

import json

import pytest

from nemotron.steps.data_prep.prompt_pool import pool
from tests.steps.data_prep.prompt_pool import fixtures
from tests.steps.rl.nemo_rl.anchored_rlvr.reference import needs_reference, run_reference

pytestmark = needs_reference

REFERENCE_SCRIPT = """
from pathlib import Path
from nemotron.recipes.latent.stage0_teacher import prompts as P
from nemotron.recipes.latent.stage0_teacher import nv_sources as NV

store = payload["store"]
P._download = lambda repo, filename, revision: Path(store["files"][f"{repo}|{filename}"])
P._read_parquet = P._read_jsonl
NV._repo_rows = lambda repo, revision=None, include="": P._read_jsonl(Path(store["repos"][repo]))
texts = P.eval_texts(payload["decon"])
P.eval_texts = lambda cfg: payload["texts"]
pool, summary = P.build_pool(payload["cfg"])
result = {"pool": pool, "summary": summary, "available": dict(NV.AVAILABLE), "eval_texts": texts}
"""


def _eval_store(tmp_path, store):
    """Eval files for ``eval_texts`` (GSM8K test, MATH-500, GPQA copy, IFEval, LiveCodeBench) and a bench glob."""
    files = {
        "openai/gsm8k|main/test-00000-of-00001.parquet": [{"question": "gsm test question one"}],
        "HuggingFaceH4/MATH-500|test.jsonl": [{"problem": "math five hundred problem"}],
        "IFM/guru-RL-92k|offline_eval/stem__gpqa_diamond_198.parquet": [
            {"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "gpqa diamond item"}]}
        ],
        "google/IFEval|ifeval_input_data.jsonl": [{"prompt": "ifeval prompt text"}],
        "livecodebench/code_generation_lite|test5.jsonl": [{"question_content": "lcb five"}],
        "livecodebench/code_generation_lite|test6.jsonl": [{"question_content": "lcb six"}],
    }
    for key, rows in files.items():
        store["files"][key] = fixtures._jsonl(
            tmp_path / "eval" / (key.replace("/", "_").replace("|", "_") + ".jsonl"), rows
        )
    bench = tmp_path / "bench" / "a" / "tasks.json"
    bench.parent.mkdir(parents=True)
    bench.write_text(json.dumps({"tasks": [{"instr": "x" * 70, "short": "too short"}, ["y" * 61]]}))
    return {"lcb_revision": "r", "bench_files": [str(tmp_path / "bench" / "**" / "tasks.json"), None]}


@pytest.mark.parametrize("seed", [0, 3])
def test_pool_matches_reference(tmp_path, monkeypatch, seed: int) -> None:
    store = fixtures.make_store(tmp_path, seed=seed)
    fixtures.install(monkeypatch, store)
    decon = _eval_store(tmp_path, store)
    cfg = fixtures.pool_config(store)
    cfg["seed"] = seed
    clean, _ = pool.build_pool(cfg, texts=[])
    # eval texts that hit a few pool prompts by a shared 13-gram, and one short exact match
    texts = [
        "prefix " + r["messages"][-1]["content"] + " suffix"
        for r in clean[:: max(1, len(clean) // 6)]
        if len(pool._words(r["messages"][-1]["content"])) >= 13
    ]
    texts += [next(r["messages"][-1]["content"] for r in clean if len(pool._words(r["messages"][-1]["content"])) < 13)]
    ours, summary = pool.build_pool(cfg, texts=texts)
    ref = run_reference(
        REFERENCE_SCRIPT,
        {
            "store": store,
            "cfg": cfg,
            "texts": texts,
            "decon": {**decon, "bench_files": [p for p in decon["bench_files"] if p]},
        },
    )
    assert [r["id"] for r in ours] == [r["id"] for r in ref["pool"]]
    assert ours == ref["pool"]
    assert summary["dropped"] == ref["summary"]["dropped"] and summary["by_domain"] == ref["summary"]["by_domain"]
    assert any(k.endswith(":eval_overlap") for k in summary["dropped"])
    assert any(k.endswith(":duplicate") for k in summary["dropped"])
    nv_keys = {k: v for k, v in summary["available"].items() if k.startswith(("nv_", "toolpivot_grounded"))}
    assert nv_keys == ref["available"]
    assert pool.eval_texts(decon) == ref["eval_texts"]
