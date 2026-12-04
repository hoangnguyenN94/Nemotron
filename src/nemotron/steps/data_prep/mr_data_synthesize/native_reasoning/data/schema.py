from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from native_reasoning.data.constants import (
    DOMAIN,
    GATED_ARM,
    GATED_FIELDS,
    GUIDED_FIELDS,
    HINT_HEADER,
    HINT_STRATEGY,
    LABEL_FIELDS,
    LICENSE,
    PROMPT_FIELDS,
    PROMPT_LANGUAGE,
    SOURCE,
    SOURCE_SPLIT,
    SPLIT,
    TASK,
)
from native_reasoning.eval.contamination import ContaminationError, assert_train_record, gold_fields_present
from native_reasoning.eval.constants import GOLD_FIELDS


class TrainSchemaError(ValueError):
    """Train/label shard violated the dataset v0 contract."""


def strip_gold_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key not in GOLD_FIELDS}


def refuse_gold(record: Mapping[str, Any], *, where: str) -> None:
    leaked = gold_fields_present(record)
    if leaked:
        raise ContaminationError(f"gold fields on {where}: {leaked}")


def validate_train_record(
    record: Mapping[str, object],
    eval_ids: Iterable[str],
    *,
    fields: tuple[str, ...] | None = None,
) -> None:
    refuse_gold(record, where="train record")
    assert_train_record(record, eval_ids)
    if str(record.get("source") or "") != SOURCE:
        raise TrainSchemaError(f"train source must be {SOURCE}")
    if str(record.get("path") or "") != "train":
        raise TrainSchemaError("train record path must be 'train'")
    if fields:
        missing = [key for key in fields if key not in record]
        if missing:
            raise TrainSchemaError(f"missing fields: {missing}")


def prompt_record(
    *,
    item_id: str,
    question: str,
    difficulty: int | None,
    provenance: dict[str, str],
    license_text: str = LICENSE,
) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "source": SOURCE,
        "source_split": SOURCE_SPLIT,
        "split": SPLIT,
        "task": TASK,
        "domain": DOMAIN,
        "difficulty": difficulty,
        "question": question,
        "prompt_language": PROMPT_LANGUAGE,
        "license": license_text,
        "provenance": provenance,
        "path": "train",
    }


def guided_user_message(question: str, hint: str, header: str = HINT_HEADER) -> str:
    q = (question or "").rstrip()
    body = (hint or "").strip()
    if not body:
        return q
    return f"{q}\n\n{header}\n{body}"


def unassisted_user_message(question: str) -> str:
    return (question or "").rstrip()


def guided_record(
    *,
    item_id: str,
    question: str,
    label: str,
    vote_n: int,
    hint: str,
    hint_source_seed: int | None,
    hint_strategy: str = HINT_STRATEGY,
) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "source": SOURCE,
        "split": SPLIT,
        "task": TASK,
        "prompt_language": PROMPT_LANGUAGE,
        "question": question,
        "label": str(label),
        "vote_n": int(vote_n),
        "hint": hint,
        "hint_strategy": hint_strategy,
        "hint_source_seed": hint_source_seed,
        "unassisted_user": unassisted_user_message(question),
        "guided_user": guided_user_message(question, hint),
        "path": "train",
    }


PROMPT_REQUIRED = PROMPT_FIELDS
LABEL_REQUIRED = LABEL_FIELDS
GUIDED_REQUIRED = GUIDED_FIELDS
GATED_REQUIRED = GATED_FIELDS

_FORBIDDEN_KEYS = (
    "hint",
    "guided_user",
    "hint_strategy",
    "hint_source_seed",
    "messages",
    "reasoning_content",
)


def gated_record(
    *,
    item_id: str,
    source: str,
    question: str,
    label: str,
    prompt_language: str,
    split: str = SPLIT,
    task: str = TASK,
    vote_n: int | None = None,
    language_code: str | None = None,
    domain: str | None = None,
) -> dict[str, Any]:
    q = unassisted_user_message(question)
    rec: dict[str, Any] = {
        "item_id": item_id,
        "source": source,
        "split": split,
        "task": task,
        "prompt_language": prompt_language,
        "question": q,
        "label": str(label).strip(),
        "unassisted_user": q,
        "path": "train",
        "arm": GATED_ARM,
    }
    if vote_n is not None:
        rec["vote_n"] = int(vote_n)
    if language_code:
        rec["language_code"] = language_code
    if domain:
        rec["domain"] = domain
    return rec


def validate_gated_record(record: Mapping[str, object], eval_ids: Iterable[str]) -> None:
    refuse_gold(record, where="gated record")
    assert_train_record(record, eval_ids)
    if str(record.get("path") or "") != "train":
        raise TrainSchemaError("gated record path must be 'train'")
    if str(record.get("arm") or "") != GATED_ARM:
        raise TrainSchemaError(f"gated record arm must be {GATED_ARM}")
    missing = [key for key in GATED_FIELDS if key not in record]
    if missing:
        raise TrainSchemaError(f"missing fields: {missing}")
    question = unassisted_user_message(str(record.get("question") or ""))
    user = str(record.get("unassisted_user") or "")
    if user != question:
        raise TrainSchemaError("unassisted_user must equal the plain question")
    if HINT_HEADER in user:
        raise TrainSchemaError("hint header leaked into unassisted_user")
    for key in _FORBIDDEN_KEYS:
        value = record.get(key)
        if value not in (None, "", []):
            raise TrainSchemaError(f"gated record must not carry {key}")
    if not str(record.get("label") or "").strip():
        raise TrainSchemaError("gated record missing label")
    if not question:
        raise TrainSchemaError("gated record missing question")
