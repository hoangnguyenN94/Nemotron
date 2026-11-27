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

"""The multilingual efficiency suite: six capabilities per language, each paired with English on the same items.

| Capability         | Vietnamese     | Hindi          | English reference          |
|--------------------|----------------|----------------|----------------------------|
| Grade-school maths | MGSM-vi        | GSM8K-hi       | MGSM-en, GSM8K-en          |
| Hard maths         | PolyMath-vi    | PluraMath-hi   | PolyMath-en (same 500)     |
| General knowledge  | MMLU-ProX-vi   | MMLU-ProX-hi   | MMLU-ProX-en               |
| Local knowledge    | VMLU           | MILU           | -                          |
| Open-ended quality | m-ArenaHard-vi | m-ArenaHard-hi | m-ArenaHard-en             |
| Agent tasks        | SEATau-vi      | τ-bench 2.0 hi | τ-bench 2.0 en             |

The first five rows are lm-eval tasks (``tasks/``, generated from ``FAMILIES`` by ``generate_tasks.py``); agent
tasks run through ``agentic.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

LANGUAGES = ("en", "vi", "hi")
CONDITIONS = ("think", "nothink")
# PolyMath / PluraMath: four difficulty levels, reported as the 1/2/4/8-weighted mean (PolyMath's own metric)
LEVELS = {"low": 1, "medium": 2, "high": 4, "top": 8}


@dataclass(frozen=True)
class Family:
    name: str  # task ids are mleff_<name>_<lang>[_<level>]_<cond>
    label: str  # row label in the summary table
    langs: tuple[str, ...]
    dataset: dict[str, str]  # lang -> "dataset_path: ...\n[dataset_name: ...\n]"
    split: str
    process_docs: dict[str, str] | str  # utils function, per language or shared
    prompt: str  # utils prompt prefix: <prompt>_think / <prompt>_nothink
    scorer: str
    levels: bool = False  # one task per PolyMath level (split = level)
    metric: str = "acc"
    extra: dict = field(default_factory=dict)


def _ds(path: str, name: str | None = None) -> str:
    return f"dataset_path: {path}\n" + (f"dataset_name: {name}\n" if name else "")


FAMILIES = (
    Family(
        "mgsm",
        "MGSM",
        ("en", "vi"),
        {lang: _ds("CohereLabs/global-mgsm", lang) for lang in ("en", "vi")},
        "test",
        "process_mgsm",
        "gsm",
        "process_gsm_results",
    ),
    Family(
        "gsm8k",
        "GSM8K",
        ("en", "hi"),
        {"en": _ds("openai/gsm8k", "main"), "hi": _ds("nvidia/GSM8K-Hi")},
        "test",
        {"en": "process_gsm8k_en", "hi": "process_gsm8k_hi"},
        "gsm",
        "process_gsm_results",
    ),
    Family(
        "polymath",
        "PolyMath",
        ("en", "vi"),
        {lang: _ds("Qwen/PolyMath", lang) for lang in ("en", "vi")},
        "",
        "process_polymath",
        "polymath",
        "process_polymath_results",
        levels=True,
    ),
    # PluraMath extends PolyMath's 18 languages with Hindi (same items, same levels)
    Family(
        "pluramath",
        "PluraMath",
        ("hi",),
        {"hi": _ds("tum-nlp/PluraMath", "hi")},
        "",
        "process_polymath",
        "polymath",
        "process_polymath_results",
        levels=True,
    ),
    Family(
        "mmluprox",
        "MMLU-ProX",
        LANGUAGES,
        {lang: _ds("li-lab/MMLU-ProX-Lite", lang) for lang in LANGUAGES},
        "test",
        "process_mmluprox",
        "mcq",
        "process_mcq_results",
    ),
    Family(
        "vmlu",
        "VMLU",
        ("vi",),
        {"vi": _ds("Hamana0509/VMLU")},
        "validation",
        "process_vmlu",
        "vmlu",
        "process_vmlu_results",
    ),
    Family(
        "milu",
        "MILU",
        ("hi",),
        {"hi": _ds("ai4bharat/MILU", "Hindi")},
        "test",
        "process_milu",
        "mcq",
        "process_mcq_results",
    ),
    # judged pairwise afterwards: thinking-OFF answer vs the same model's thinking-ON answer (arena_judge.py)
    Family(
        "arenahard",
        "m-ArenaHard (win % vs ON)",
        LANGUAGES,
        {lang: _ds("CohereLabs/m-ArenaHard", lang) for lang in LANGUAGES},
        "test",
        "process_arena",
        "arena",
        "process_arena_results",
        metric="answered",
    ),
)
BY_NAME = {f.name: f for f in FAMILIES}

# agent benchmarks (agentic.py): name -> (language, row label)
AGENTIC = {"tau-en": ("en", "τ-bench 2.0"), "tau-hi": ("hi", "τ-bench 2.0"), "seatau-vi": ("vi", "SEATau")}


def task_names(family: Family, lang: str, cond: str) -> list[str]:
    if family.levels:
        return [f"mleff_{family.name}_{lang}_{lv}_{cond}" for lv in LEVELS]
    return [f"mleff_{family.name}_{lang}_{cond}"]
