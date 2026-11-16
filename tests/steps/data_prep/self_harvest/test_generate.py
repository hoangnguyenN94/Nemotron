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

"""Generate mode's sharding, resume and settings record with fake vLLM / tokenizer modules (no GPU)."""

from __future__ import annotations

import json
import sys
import types

import pytest

from nemotron.steps.data_prep.self_harvest import harvest
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import processor

CLOSE, EOT = 1, 2


class FakeTok:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i > 2)


class FakeLLM:
    calls: list[int] = []

    def __init__(self, **kwargs):
        FakeLLM.calls.append(0)

    def generate(self, inputs, params, use_tqdm=False):
        FakeLLM.calls[-1] += len(inputs)
        out = []
        for inp, p in zip(inputs, params):
            pid, thinking = inp["prompt_token_ids"]
            answer = pid.split(":")[1]
            texts = [f"\\boxed{{{answer}}}", f"\\boxed{{{answer}}}", "\\boxed{999}"][: p.n]
            outs = []
            for t in texts:
                gen = ([ord("r"), CLOSE] if thinking else []) + [ord(c) for c in t] + [EOT]
                outs.append(types.SimpleNamespace(token_ids=gen, finish_reason="stop"))
            out.append(types.SimpleNamespace(outputs=outs))
        return out


class FakeParams:
    def __init__(self, n, **kwargs):
        self.n = n


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeParams))
    tf = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeTok()))
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setattr(
        processor,
        "prompt_ids",
        lambda tok, messages, thinking, family, tools=None: (messages[-1]["content"], thinking),
    )
    monkeypatch.setattr(processor, "special_ids", lambda tok, family: (CLOSE, EOT))
    monkeypatch.setattr(processor, "show_tokens", lambda tok, family: None)
    FakeLLM.calls = []


def _prompts(tmp_path, n=24):
    path = tmp_path / "prompts.jsonl"
    rows = [
        {
            "id": f"p:{i}",
            "domain": "math/x",
            "messages": [{"role": "user", "content": f"p:{i}"}],
            "reference": str(i) if i % 4 else None,
        }
        for i in range(n)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path, rows


def _run(prompts, out, **kw):
    return harvest.generate(prompts, out, model="m", family="qwen3", samples=3, chunk_size=5, **kw)


def test_shards_partition_and_resume(tmp_path, fakes) -> None:
    prompts, rows = _prompts(tmp_path)
    out = tmp_path / "h"
    for k in range(3):
        _run(prompts, out, shard=k, num_shards=3)
    ids = [r["id"] for r in harvest.read_records(out / "on")]
    assert sorted(ids) == sorted(r["id"] for r in rows) and len(ids) == len(set(ids))
    for k in range(3):
        shard = [
            json.loads(x)["id"] for x in (out / "on" / "shards" / f"shard_{k:02d}.jsonl").read_text().splitlines()
        ]
        assert all(harvest.shard_of(i, 3) == k for i in shard)
    assert sum(FakeLLM.calls) == 2 * len(rows)

    # resume: nothing to do -> no engine; a torn last line is regenerated
    FakeLLM.calls = []
    _run(prompts, out, shard=0, num_shards=3)
    assert FakeLLM.calls == []
    path = out / "off" / "shards" / "shard_00.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:10])
    _run(prompts, out, shard=0, num_shards=3)
    assert FakeLLM.calls == [1]
    assert [json.loads(x)["id"] for x in path.read_text().splitlines()][:-1] == [
        json.loads(x)["id"] for x in lines[:-1]
    ]
    assert len(path.read_text().splitlines()) == len(lines)


def test_labels_and_settings(tmp_path, fakes) -> None:
    prompts, _ = _prompts(tmp_path, n=8)
    out = tmp_path / "h"
    paths = _run(prompts, out, min_agreement=0.6)
    recs = {r["id"]: r for r in harvest.read_records(paths["on"])}
    assert recs["p:1"]["label"]["source"] == "verified" and recs["p:1"]["label"]["keep"] == [0, 1]
    assert recs["p:0"]["label"]["source"] == "majority" and recs["p:0"]["label"]["value"] == "0"  # 2/3 >= 0.6
    assert recs["p:1"]["samples"][0] == {
        "trace": "r",
        "post": "\\boxed{1}",
        "finished": True,
        "tokens": 12,
        "finish_reason": "stop",
        "final": "1",
        "final_span": "\\boxed{1}",
        "final_kind": "boxed",
    }
    off = {r["id"]: r for r in harvest.read_records(paths["off"])}
    assert off["p:1"]["samples"][0]["trace"] == ""
    settings = json.loads((out / "on" / "settings.json").read_text())
    assert settings["min_agreement"] == 0.6 and settings["thinking"] and settings["num_shards"] == 1
    assert json.loads((out / "off" / "settings.json").read_text())["max_tokens"] == 4096
    with pytest.raises(ValueError, match="other settings"):
        _run(prompts, out, min_agreement=0.75)
    with pytest.raises(ValueError, match="shard must be"):
        _run(prompts, tmp_path / "x", shard=2, num_shards=2)
