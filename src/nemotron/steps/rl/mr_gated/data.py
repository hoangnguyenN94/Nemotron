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

"""Training rows for gated GRPO: GSM8K in Vietnamese plus a scope-preserving share of English.

Every row satisfies the gated prompt contract in ``schema.py``: the prompt is
the plain question and the row carries a label, never a gold field. Labels are
the datasets' reference answers.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nemotron.steps.rl.mr_gated.schema import GATED_ARM, validate_gated_record

VI_DATASET = "namfam/gsm8k-vietnamese"
EN_DATASET = "openai/gsm8k"
VI_SOURCE = "gsm8k_train_vi"
EN_SOURCE = "gsm8k_train_en"

_CALC = re.compile(r"<<([^>=]*)=")


def scope_key(solution: str) -> tuple[int, str]:
    """Number of calculation steps and the arithmetic operations in a GSM8K reference solution."""
    calcs = _CALC.findall(solution)
    return len(calcs), "".join(sorted(set(re.findall(r"[-+*/]", "".join(calcs)))))


def spread_subset(items: Sequence[Any], fraction: float, key: Callable[[Any], Any]) -> list[Any]:
    """Evenly spaced picks from ``items`` sorted by ``key``.

    Sorting by scope first means every kind of item keeps its share of the
    subset, and the picks inside one kind cover its whole range.
    """
    ordered = sorted(items, key=key)
    count = int(len(ordered) * fraction)
    return [ordered[int((i + 0.5) * len(ordered) / count)] for i in range(count)]


def gated_row(source: str, index: int, split: str, lang: str, question: str, label: str) -> dict[str, Any]:
    question = question.strip()
    return {
        "item_id": f"{source}:{index}",
        "source": source,
        "split": split,
        "task": "numeric",
        "prompt_language": lang,
        "question": question,
        "label": label.strip().replace(",", ""),
        "unassisted_user": question,
        "path": "train",
        "arm": GATED_ARM,
    }


def build_rows(split: str = "train", english_fraction: float = 0.25, seed: int = 42) -> list[dict[str, Any]]:
    """All Vietnamese questions of ``split`` plus ``english_fraction`` of their English originals, shuffled.

    The Vietnamese ``train`` and ``val`` splits partition the GSM8K train set by
    its ``index`` column, so English rows are drawn only from the questions of
    the same split. The GSM8K test split is never loaded.
    """
    from datasets import load_dataset

    vietnamese = load_dataset(VI_DATASET)[split]
    rows = [gated_row(VI_SOURCE, row["index"], split, "vi", row["problem"], str(row["answer"])) for row in vietnamese]
    if english_fraction > 0:
        english = load_dataset(EN_DATASET, "main")["train"]
        paired = [(index, english[index]) for index in vietnamese["index"]]
        chosen = spread_subset(
            paired,
            english_fraction,
            key=lambda pair: (*scope_key(pair[1]["answer"]), len(pair[1]["question"]), pair[0]),
        )
        rows += [
            gated_row(EN_SOURCE, index, split, "en", row["question"], row["answer"].split("####")[1])
            for index, row in chosen
        ]
    random.Random(seed).shuffle(rows)
    for row in rows:
        validate_gated_record(row)
    return rows


def has_question_text(prompt: str) -> bool:
    """False when the prompt is nothing but an answer-format note such as "put the answer in \\boxed{}"."""
    return any(line.strip() and "\\boxed" not in line for line in prompt.splitlines())


def _without_duplicate_messages(row: dict[str, Any]) -> dict[str, Any]:
    """Drop a messages field that only repeats the question and the label.

    The NeMo-RL JSONL export stores that pair next to the gated fields. Training
    rebuilds the chat from the plain question, so this copy is not the prompt.
    A messages field that says something else is left in place and still fails
    the gated contract.
    """
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return row
    user = next(
        (item.get("content") for item in messages if isinstance(item, dict) and item.get("role") == "user"),
        None,
    )
    assistant = next(
        (item.get("content") for item in messages if isinstance(item, dict) and item.get("role") == "assistant"),
        None,
    )
    if user != row.get("unassisted_user") or str(assistant) != str(row.get("label")):
        return row
    cleaned = dict(row)
    cleaned.pop("messages", None)
    return cleaned


def load_gated_jsonl(
    path: str, split: str = "train", seed: int = 42, drop_empty_questions: bool = True
) -> list[dict[str, Any]]:
    """Prepared gated rows from a JSONL file, shuffled.

    ``path`` is the JSONL itself, or a JSON build report whose ``split`` entry
    (``train`` / ``val``) names it. Every row must satisfy the gated prompt
    contract. Rows whose prompt lost its question and holds only the
    answer-format note are dropped, since no response to them can be judged.
    """
    source = Path(path)
    if source.suffix == ".json":
        source = Path(json.loads(source.read_text(encoding="utf-8"))[split])
    with source.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rows = [_without_duplicate_messages(row) for row in rows]
    if drop_empty_questions:
        rows = [row for row in rows if has_question_text(str(row.get("unassisted_user") or ""))]
    for row in rows:
        validate_gated_record(row)
    random.Random(seed).shuffle(rows)
    return rows
