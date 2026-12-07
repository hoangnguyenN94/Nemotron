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

"""Chat-format SFT rows from one language subset of Tiny Aya multilingual reasoning.

Each dataset row holds a question, a thinking trace and an answer in the subset's
language, plus the English originals of all three. A row therefore gives two
training examples: one in the subset language and one in English. Examples that
loop, have an over-long think, or would not fit the training sequence length are
dropped, because the packing step would otherwise cut off the end of the answer
and SFT would otherwise teach unclosed or looping traces.
"""

from __future__ import annotations

import collections
import json
import logging
import random
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from nemotron.steps.data_prep.mr_sft_chat.loop import is_loop, tokenize_words

logger = logging.getLogger(__name__)

TARGET_FIELDS = ("question", "thinking", "output")
ENGLISH_FIELDS = ("original_question", "original_thinking", "original_output")


def chat_record(row: Mapping[str, Any], fields: tuple[str, str, str], language: str) -> dict[str, Any] | None:
    """One user turn and one assistant turn with its reasoning, or None when a part is empty."""
    question, thinking, answer = (str(row.get(field) or "").strip() for field in fields)
    if not (question and thinking and answer):
        return None
    return {
        "id": f"{row['id']}:{language}",
        "language": language,
        "domain": row.get("domain"),
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "reasoning_content": thinking, "content": answer},
        ],
    }


def think_drop_reason(
    thinking: str,
    *,
    drop_loop: bool = True,
    max_think_chars: int | None = None,
    max_think_words: int | None = None,
) -> str | None:
    """Return ``loop`` or ``long_think`` when the trace should not enter SFT."""
    text = (thinking or "").strip()
    if not text:
        return "empty"
    if drop_loop and is_loop(text):
        return "loop"
    if max_think_chars and len(text) > int(max_think_chars):
        return "long_think"
    if max_think_words and len(tokenize_words(text)) > int(max_think_words):
        return "long_think"
    return None


def _try_record(
    row: Mapping[str, Any],
    lang: str,
    fields: tuple[str, str, str],
    stats: collections.Counter[str],
    *,
    count_tokens: Callable[[list[dict[str, Any]]], int] | None,
    max_tokens: int | None,
    drop_loop: bool,
    max_think_chars: int | None,
    max_think_words: int | None,
) -> dict[str, Any] | None:
    """One filtered chat record, or None after counting why it was dropped."""
    record = chat_record(row, fields, lang)
    if record is None:
        stats[f"{lang}_empty"] += 1
        return None
    reason = think_drop_reason(
        record["messages"][1]["reasoning_content"],
        drop_loop=drop_loop,
        max_think_chars=max_think_chars,
        max_think_words=max_think_words,
    )
    if reason:
        stats[f"{lang}_{reason}"] += 1
        return None
    if max_tokens and count_tokens and count_tokens(record["messages"]) > max_tokens:
        stats[f"{lang}_too_long"] += 1
        return None
    return record


def build_records(
    rows: Iterable[Mapping[str, Any]],
    *,
    language: str,
    include_english: bool = True,
    english_frac: float | None = None,
    english_seed: int = 42,
    count_tokens: Callable[[list[dict[str, Any]]], int] | None = None,
    max_tokens: int | None = None,
    drop_loop: bool = True,
    max_think_chars: int | None = None,
    max_think_words: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Chat records for ``rows`` and, per language, how many were kept, empty, looping, long, or too long.

    ``include_english`` dual-emits every row in the subset language and English.
    ``english_frac`` (recipe replay) instead keeps one example per source row and
    swaps that fraction to the English original. ``english_frac`` wins when set.
    """
    frac = None if english_frac is None else float(english_frac)
    if frac is not None and not 0.0 < frac < 1.0:
        raise ValueError(f"english_frac must be in (0, 1), got {english_frac}")
    replay = frac is not None
    want_english = bool(include_english) or replay
    filter_kwargs = dict(
        count_tokens=count_tokens,
        max_tokens=max_tokens,
        drop_loop=drop_loop,
        max_think_chars=max_think_chars,
        max_think_words=max_think_words,
    )
    stats: collections.Counter[str] = collections.Counter()
    if not replay:
        variants = [(language, TARGET_FIELDS)] + ([("en", ENGLISH_FIELDS)] if want_english else [])
        records: list[dict[str, Any]] = []
        for row in rows:
            for lang, fields in variants:
                record = _try_record(row, lang, fields, stats, **filter_kwargs)
                if record is None:
                    continue
                stats[f"{lang}_kept"] += 1
                records.append(record)
        return records, dict(stats)

    pairs: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]] = []
    for index, row in enumerate(rows):
        vi = _try_record(row, language, TARGET_FIELDS, stats, **filter_kwargs)
        en = _try_record(row, "en", ENGLISH_FIELDS, stats, **filter_kwargs)
        pairs.append((str(row.get("id") or index), vi, en))
    swappable = [key for key, vi, en in pairs if vi is not None and en is not None]
    n_vi = sum(vi is not None for _, vi, _ in pairs)
    n_swap = min(len(swappable), int(round(frac * n_vi)))
    swap_keys = set(random.Random(int(english_seed)).sample(swappable, n_swap)) if n_swap else set()
    records = []
    for key, vi, en in pairs:
        if vi is None:
            continue
        if key in swap_keys and en is not None:
            stats["en_kept"] += 1
            stats["en_swapped"] += 1
            records.append(en)
        else:
            stats["vi_kept"] += 1
            records.append(vi)
    stats["english_frac"] = frac
    stats["english_seed"] = int(english_seed)
    stats["n_swap"] = n_swap
    return records, dict(stats)


def token_counter(tokenizer_name: str) -> Callable[[list[dict[str, Any]]], int]:
    """Token count of a conversation rendered with the tokenizer's own chat template."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def count(messages: list[dict[str, Any]]) -> int:
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return count


def run_mr_sft_chat(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Write ``<split>.jsonl``, a packing blend per split and ``stats.json`` under ``output_dir``."""
    from datasets import load_dataset

    output_dir = Path(str(cfg["output_dir"])).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    language = str(cfg["subset"])
    max_tokens = cfg.get("max_tokens")
    count_tokens = token_counter(str(cfg["tokenizer"])) if max_tokens else None
    drop_loop = bool(cfg.get("drop_loop", True))
    max_think_chars = cfg.get("max_think_chars")
    max_think_words = cfg.get("max_think_words")
    english_frac = cfg.get("english_frac")
    english_seed = int(cfg.get("english_seed", 42))

    stats: dict[str, Any] = {
        "dataset": cfg["dataset"],
        "subset": language,
        "include_english": bool(cfg.get("include_english", True)),
        "english_frac": english_frac,
        "english_seed": english_seed,
        "tokenizer": cfg.get("tokenizer"),
        "max_tokens": max_tokens,
        "drop_loop": drop_loop,
        "max_think_chars": max_think_chars,
        "max_think_words": max_think_words,
        "splits": {},
    }
    for name, hf_split in dict(cfg["splits"]).items():
        rows = load_dataset(str(cfg["dataset"]), language, split=str(hf_split))
        if cfg.get("max_rows"):
            rows = rows.select(range(min(int(cfg["max_rows"]), len(rows))))
        records, counts = build_records(
            rows,
            language=language,
            include_english=stats["include_english"],
            english_frac=english_frac,
            english_seed=english_seed,
            count_tokens=count_tokens,
            max_tokens=max_tokens,
            drop_loop=drop_loop,
            max_think_chars=max_think_chars,
            max_think_words=max_think_words,
        )
        path = output_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        blend = {"datasets": [{"name": f"mr_sft_{language}_{name}", "path": str(path)}]}
        (output_dir / f"blend_{name}.json").write_text(json.dumps(blend, indent=2) + "\n", encoding="utf-8")
        stats["splits"][name] = {"source_split": hf_split, "rows": len(rows), "examples": len(records), **counts}
        logger.info("%s: %d rows -> %d examples %s -> %s", name, len(rows), len(records), counts, path)

    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats
