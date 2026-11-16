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

"""Shared helpers of the prompt-pool loaders: pinned-revision file access, the pool record and deterministic sampling.

Sources are read as raw parquet / jsonl files via ``huggingface_hub`` (no ``datasets`` dependency). Loaders call the
readers through this module (``common._download`` ...), so tests can replace them with local fixtures.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

BOXED_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
MCQ_BOXED_SUFFIX = "\n\nPut the letter of the correct option (and only the letter) within \\boxed{}."

IFEVAL_PREFIX = "ifeval:"
"""Reference of instruction-following prompts: this prefix + JSON {key, prompt, instruction_id_list, kwargs}."""

AVAILABLE: Counter[str] = Counter()
"""Rows per source (and file / task) that passed the loader's filters, before sampling. Reset by ``build_pool``."""

# The 25 instruction ids of IFEval (lm-eval 0.4.8's checkers implement exactly these).
IFEVAL_IDS = frozenset(
    {
        "change_case:capital_word_frequency",
        "change_case:english_capital",
        "change_case:english_lowercase",
        "combination:repeat_prompt",
        "combination:two_responses",
        "detectable_content:number_placeholders",
        "detectable_content:postscript",
        "detectable_format:constrained_response",
        "detectable_format:json_format",
        "detectable_format:multiple_sections",
        "detectable_format:number_bullet_lists",
        "detectable_format:number_highlighted_sections",
        "detectable_format:title",
        "keywords:existence",
        "keywords:forbidden_words",
        "keywords:frequency",
        "keywords:letter_frequency",
        "language:response_language",
        "length_constraints:nth_paragraph_first_word",
        "length_constraints:number_paragraphs",
        "length_constraints:number_sentences",
        "length_constraints:number_words",
        "punctuation:no_comma",
        "startend:end_checker",
        "startend:quotation",
    }
)


def _download(repo: str, filename: str, revision: str | None) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_repo_rows(repo: str, revision: str | None = None, include: str = "", batch_size: int = 2048):
    """Rows of a dataset repo's parquet / jsonl data files, streamed (parquet in record batches, jsonl by line), so
    large repos are filtered without holding every row in memory."""
    from huggingface_hub import list_repo_files

    for f in sorted(list_repo_files(repo, repo_type="dataset", revision=revision)):
        if include and include not in f:
            continue
        if f.endswith(".parquet"):
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(_download(repo, f, revision)).iter_batches(batch_size=batch_size):
                yield from batch.to_pylist()
        elif f.endswith(".jsonl"):
            with open(_download(repo, f, revision)) as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)


def _repo_rows(repo: str, revision: str | None = None, include: str = "") -> list[dict[str, Any]]:
    """Every row of a dataset repo's parquet / jsonl data files (optionally only paths containing ``include``)."""
    from huggingface_hub import list_repo_files

    rows: list[dict[str, Any]] = []
    for f in sorted(list_repo_files(repo, repo_type="dataset", revision=revision)):
        if include and include not in f:
            continue
        if f.endswith(".parquet"):
            rows += _read_parquet(_download(repo, f, revision))
        elif f.endswith(".jsonl"):
            rows += _read_jsonl(_download(repo, f, revision))
    return rows


def _record(source: str, orig_id: Any, domain: str, content: str, reference: Any, **meta: Any) -> dict[str, Any]:
    return {
        "id": f"{source}:{orig_id}",
        "source": source,
        "domain": domain,
        "messages": [{"role": "user", "content": content}],
        "reference": None if reference is None else str(reference),
        "meta": meta,
    }


def _sample(rows: list[Any], count: int, seed: int, key: str) -> list[Any]:
    """Deterministic sample of ``count`` rows (all rows when count >= len)."""
    if count >= len(rows):
        return list(rows)
    rng = random.Random(f"{seed}:{key}")
    return rng.sample(rows, count)


def _ascii_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / max(1, len(letters))
