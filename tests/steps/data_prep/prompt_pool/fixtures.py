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

"""Tiny synthetic dataset repos for the prompt-pool loaders (no downloads).

``make_store`` writes every file as jsonl under a temp dir and returns ``{"files": {"repo|filename": path},
"repos": {repo: path}}``; ``install`` points ``common._download`` / ``_repo_rows`` / ``iter_repo_rows`` / ``_read_parquet`` at it.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

WORDS = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda omicron sigma tau upsilon phi chi psi omega "
    "river stone cloud lamp forest engine planet window garden bridge"
).split()

IF_IDS = ["punctuation:no_comma", "detectable_format:title", "keywords:existence", "change_case:english_lowercase"]


def _text(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def _rcp(user: str, system: str | None = None, tools: list | None = None) -> dict[str, Any]:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return {"input": msgs, **({"tools": tools} if tools else {})}


def nv_rows(rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    repos: dict[str, list[dict[str, Any]]] = {}
    omr = []
    for i in range(40):
        q = f"Compute item {i}: {_text(rng, 12)}?"
        a = str(rng.randint(1, 999)) if i % 7 else "this answer is plainly prose text"
        omr.append({"question": q if i % 11 else "Compute item 0 duplicate?", "expected_answer": a})
    omr.append({"question": "", "expected_answer": "3"})
    repos["nvidia/Nemotron-RL-math-OpenMathReasoning"] = omr
    repos["nvidia/AceReason-Math"] = [
        {"problem": f"Ace {i}: {_text(rng, 10)}", "answer": str(i) * (1 if i % 5 else 50)} for i in range(30)
    ]
    mcqa = []
    for i in range(40):
        opts = [{"A": "first"}, {"B": "second"}, {"C": "third"}] + ([{"D": "fourth"}] if i % 6 else [])
        q = f"Question {i} about {_text(rng, 8)}?"
        user = f"Answer the following multiple choice question. Think.\n\n{q}\nA) first\nB) second\nC) third\nD) x"
        mcqa.append(
            {
                "options": opts,
                "expected_answer": "ABCD"[i % 4],
                "responses_create_params": _rcp(user),
                "reward_profiles": [{"pass_rate": (i % 10) / 9}] if i % 3 else [],
            }
        )
    repos["nvidia/Nemotron-RL-knowledge-mcqa"] = mcqa
    nvif = []
    for i in range(40):
        ids = rng.sample(IF_IDS, rng.randint(1, 3)) + (["unknown:id"] if i % 9 == 0 else [])
        kw = [{"keywords": ["river"]} if x == "keywords:existence" else {"unused": None} for x in ids]
        text = f"Write about {_text(rng, 6)}." if i % 13 else "Écrivez à propos de ça éèàù çôîâ"
        nvif.append({"id": i, "prompt": text, "instruction_id_list": ids, "kwargs": json.dumps(kw) if i % 2 else kw})
    repos["nvidia/Nemotron-RL-instruction_following"] = nvif
    rgym = []
    for i in range(60):
        rgym.append(
            {
                "question": f"Puzzle {i}: {_text(rng, 9)}",
                "answer": str(rng.randint(0, 50)),
                "metadata": json.dumps({"source_dataset": f"task{i % 4}"}),
            }
        )
    repos["nvidia/Nemotron-RL-ReasoningGym-v1"] = rgym
    code = []
    for i in range(30):
        n = 2 + i % 4
        code.append(
            {
                "hash_id": f"h{i}",
                "source": "cf" if i % 2 else None,
                "verifier_metadata": {
                    "unit_tests": {"inputs": [f"{j}\n" for j in range(n)], "outputs": [f"{j * 2}\n" for j in range(n)]}
                },
                "responses_create_params": _rcp(f"Program {i}: {_text(rng, 10)}"),
            }
        )
    repos["nvidia/Nemotron-RL-coding-competitive_coding"] = code
    return repos


def toolpivot_rows(rng: random.Random, kind: str, n: int = 80) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        tool = {"type": "function", "name": f"fam{i % 3}_lookup", "parameters": {"type": "object"}}
        tools = [tool] + (
            [{"type": "function", "name": "book_reservation"}, {"type": "function", "name": "get_user_details"}]
            if i % 17 == 0
            else []
        )
        code = f"X{i:03d}"
        user = f"Please check order {code} for {_text(rng, 5)}" if i % 4 else f"Please check my order {_text(rng, 5)}"
        system = None
        if kind == "conv":
            business = ["Garden Supply", "Book Club", "Airline Desk", "Pet Care"][i % 4]
            system = f"<policy>\n# {business} Agent Policy\nBe kind."
        if i % 3 == 2:
            ea = {"type": "message", "content": "Could you share the order id?"}
        else:
            ea = {"type": "function_call", "name": tool["name"], "arguments": json.dumps({"order": code})}
        rows.append(
            {
                "responses_create_params": _rcp(user, system, tools),
                "expected_action": ea,
                "trajectory_id": f"t{i // 2}",
                "pass_rate": None if i % 5 else 0.5,
            }
        )
    return rows


def agentic_rows(rng: random.Random, n: int = 30) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        code = f"Z{i:02d}"
        msgs = [
            {"role": "system", "content": "You are a helpful support agent."},
            {"role": "user", "content": f"Hi, my account is {code}. {_text(rng, 6)}"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "hidden",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "get_account", "arguments": {"account": code if i % 3 else "NOPE"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps({"status": "ok", "plan": f"P{i}"})},
            {"role": "assistant", "content": f"Your plan is P{i}."},
            {"role": "user", "content": "Upgrade it please."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"d{i}",
                        "type": "function",
                        "function": {"name": "upgrade", "arguments": json.dumps({"plan": f"P{i}"})},
                    }
                ],
            },
        ]
        tools = [
            {"type": "function", "function": {"name": "get_account"}},
            {"type": "function", "function": {"name": "upgrade"}},
        ]
        if i % 10 == 9:
            tools += [
                {"type": "function", "function": {"name": "tau_a"}},
                {"type": "function", "function": {"name": "tau_b"}},
            ]
        rows.append({"uuid": f"u{i}", "messages": msgs, "tools": tools})
    return rows


def when2call_rows(rng: random.Random, n: int = 40) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        tools = [
            json.dumps({"name": "weather", "parameters": {"type": "dict", "properties": {"city": {"type": "str"}}}})
        ]
        if i % 3 == 0:
            a = f'<TOOLCALL>[{{"name": "weather", "arguments": {{"city": "c{i}"}}}}]</TOOLCALL>'
        elif i % 3 == 1:
            a = "Which city do you mean?"
        else:
            a = (
                '<TOOLCALL>[{"name": "missing_tool", "arguments": {}}]</TOOLCALL>'
                if i % 2
                else "<TOOLCALL>not json</TOOLCALL>"
            )
        rows.append(
            {
                "messages": [{"role": "user", "content": f"Weather {i} {_text(rng, 5)}"}],
                "tools": tools,
                "chosen_response": {"role": "assistant", "content": a},
            }
        )
    return rows


def public_rows(rng: random.Random, root: Path) -> dict[str, str]:
    files = {}
    gsm = [{"question": f"Tom has {i} apples {_text(rng, 8)}", "answer": f"steps\n#### {i * 2}"} for i in range(30)]
    files["openai/gsm8k|main/train-00000-of-00001.parquet"] = _jsonl(root / "gsm8k_train.jsonl", gsm)
    for name in ("math__combined_54.4k", "codegen__leetcode2k_1.3k"):
        rows = []
        for i in range(25):
            if name.startswith("codegen"):
                gt = json.dumps({"inputs": ["1\n"], "outputs": ["2\n"]}) if i % 4 else json.dumps({"fn_name": "f"})
            else:
                gt = str(i)
            rows.append(
                {
                    "prompt": [
                        {"role": "system", "content": "s"},
                        {"role": "user", "content": f"{name} {i} {_text(rng, 9)}"},
                    ],
                    "reward_model": {"ground_truth": gt},
                    "qwen3_30b_pass_rate": (i % 5) / 4,
                    "extra_info": {"answer_type": "Integer" if i % 2 else "Expression"},
                }
            )
        files[f"IFM/guru-RL-92k|train/{name}.parquet"] = _jsonl(root / f"guru_{name}.jsonl", rows)
    web = [
        {
            "id": f"w{i}",
            "question": f"Web {i} {_text(rng, 8)}",
            "answer": str(i),
            "answer_type": ["Float", "Other"][i % 2],
            "category": ["Physics", "Biology", "Math"][i % 3],
            "difficulty": "easy",
        }
        for i in range(40)
    ]
    files["TIGER-Lab/WebInstruct-verified|data/train-00000-of-00001.parquet"] = _jsonl(root / "web.jsonl", web)
    ifm = []
    for i in range(40):
        ids = rng.sample(IF_IDS, rng.randint(1, 2))
        constraint = "Do not use any commas."
        content = f"Describe {_text(rng, 7)}. {constraint}"
        gt = [
            {
                "instruction_id": ids,
                "kwargs": [{"keywords": ["river"]} if x == "keywords:existence" else None for x in ids],
            }
        ]
        ifm.append(
            {
                "key": i,
                "messages": [{"role": "user", "content": content}],
                "ground_truth": repr(gt),
                "constraint": constraint,
            }
        )
    files["allenai/IF_multi_constraints_upto5|data/train-00000-of-00001.parquet"] = _jsonl(root / "ifm.jsonl", ifm)
    areal = []
    for i in range(30):
        dom = ["airline", "retail", "7"][i % 3]
        ans = {"tool_calls": [{"name": "lookup", "arguments": {"id": i}}]} if i % 2 else {"content": f"Done {i}."}
        areal.append(
            {
                "metadata": {
                    "correct": 1 if i % 7 else 0,
                    "reward": 1,
                    "source_dialog_id": f"{dom}_dialog_{i // 2}",
                    "reason_for_call": f"reason {_text(rng, 4)}",
                },
                "messages": [
                    {"role": "system", "content": "telecom policy"},
                    {"role": "user", "content": f"Hi {i} {_text(rng, 5)}"},
                    {"role": "user", "content": "", "tool_calls": [{"name": "toggle"}]},
                    {"role": "tool", "content": "ok"},
                ],
                "answer": ans,
            }
        )
    files["inclusionAI/AReaL-tau2-data|tau2_sft_train.jsonl"] = _jsonl(root / "areal.jsonl", areal)
    return files


def make_store(root: Path, seed: int = 0) -> dict[str, Any]:
    rng = random.Random(seed)
    repos = {
        repo: _jsonl(root / "repos" / (repo.replace("/", "__") + ".jsonl"), rows)
        for repo, rows in nv_rows(rng).items()
    }
    files = public_rows(rng, root)
    files["nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1|train.jsonl"] = _jsonl(
        root / "conv.jsonl", toolpivot_rows(rng, "conv")
    )
    files["nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1|train.jsonl"] = _jsonl(
        root / "fc.jsonl", toolpivot_rows(rng, "fc")
    )
    files["nvidia/Nemotron-Agentic-v1|data/interactive_agent.jsonl"] = _jsonl(
        root / "agentic.jsonl", agentic_rows(rng)
    )
    files["nvidia/When2Call|train/when2call_train_pref.jsonl"] = _jsonl(root / "w2c.jsonl", when2call_rows(rng))
    tools = {
        "domains": {
            "airline": {"tools": [{"type": "function", "function": {"name": "tau_a"}}]},
            "retail": {"tools": [{"name": "tau_b"}]},
            "telecom": {"tools": [{"type": "function", "function": {"name": "tau_c"}}]},
        }
    }
    (root / "tau2_tools.json").write_text(json.dumps(tools))
    return {"files": files, "repos": repos, "tau2_tools": str(root / "tau2_tools.json")}


def install(monkeypatch, store: dict[str, Any]) -> None:
    from nemotron.steps.data_prep.prompt_pool import common

    def download(repo: str, filename: str, revision: str | None) -> Path:
        return Path(store["files"][f"{repo}|{filename}"])

    def repo_rows(repo: str, revision: str | None = None, include: str = "") -> list[dict[str, Any]]:
        return common._read_jsonl(Path(store["repos"][repo]))

    monkeypatch.setattr(common, "_download", download)
    monkeypatch.setattr(common, "_repo_rows", repo_rows)
    monkeypatch.setattr(common, "iter_repo_rows",
                        lambda repo, revision=None, include="", batch_size=2048: iter(repo_rows(repo, revision, include)))
    monkeypatch.setattr(common, "_read_parquet", common._read_jsonl)


def pool_config(store: dict[str, Any]) -> dict[str, Any]:
    """Every loader (except guru gold_check) with counts below what the fixtures offer."""
    return {
        "seed": 0,
        "decontamination": {"ngram": 13},
        "sources": {
            "nv_math": {"files": {"omr": {"count": 20, "max_answer_chars": 40}, "acereason": {"count": 10}}},
            "nv_mcqa": {"count": 15, "pass_rate": [0.0, 0.9]},
            "nv_if": {"count": 12, "max_constraints": 2},
            "nv_rgym": {"count": 25, "per_task": 8, "max_answer_chars": 60},
            "nv_code": {"count": 8, "min_tests": 3},
            "toolpivot_grounded": {
                "oversample": 2,
                "files": {
                    "conv": {"count": 10, "per_group": 6, "call_share": 0.667, "max_chars": 24000},
                    "fc": {"count": 6, "per_group": 6, "call_share": 0.5},
                },
            },
            "nemotron_agentic": {
                "count": 12,
                "call_share": 0.667,
                "steps_per_dialog": 2,
                "tau2_tools_file": store["tau2_tools"],
            },
            "when2call": {"count": 10, "call_share": 0.5},
            "gsm8k": {"count": 10},
            "guru": {
                "files": {"math__combined_54.4k": {"count": 8, "max_pass_rate": 0.75}, "codegen__leetcode2k_1.3k": 5}
            },
            "webinstruct": {"per_category": 4, "exclude_answer_types": ["Other"]},
            "ifmulti": {"count": 10, "max_constraints": 2},
            "areal_tau2": {"count": 10, "steps_per_dialog": 1, "tools_file": store["tau2_tools"]},
            "toolpivot": {"files": {"fc": {"count": 8, "per_group": 10}}},
        },
    }
