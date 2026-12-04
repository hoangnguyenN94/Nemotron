from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from native_reasoning.eval.constants import EVAL_SOURCE_NAMES, GOLD_FIELDS, SOURCES


class ContaminationError(ValueError):
    """Train/label path saw an eval-bench ID, eval source, or gold field."""


def load_eval_ids(manifest_dir: str | Path) -> set[str]:
    path = Path(manifest_dir) / "eval_ids.txt"
    if not path.is_file():
        raise FileNotFoundError(f"missing eval id list: {path}")
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def gold_fields_present(record: Mapping[str, object]) -> tuple[str, ...]:
    found = []
    for key in GOLD_FIELDS:
        if key not in record:
            continue
        value = record[key]
        if value is None:
            continue
        if value == "":
            continue
        found.append(key)
    return tuple(found)


def assert_train_record(
    record: Mapping[str, object],
    eval_ids: Iterable[str],
    *,
    eval_sources: Iterable[str] = EVAL_SOURCE_NAMES,
) -> None:
    """Raise if a train/label record leaks eval IDs, eval sources, or gold."""
    leaked_gold = gold_fields_present(record)
    if leaked_gold:
        raise ContaminationError(f"gold fields on train path: {leaked_gold}")

    item_id = str(record.get("item_id") or "")
    blocked = set(eval_ids)
    if item_id and item_id in blocked:
        raise ContaminationError(f"eval-bench id on train path: {item_id}")

    source = str(record.get("source") or "")
    if source in set(eval_sources):
        raise ContaminationError(f"eval source on train path: {source}")

    role = SOURCES.get(source)
    if role is not None and role.role == "eval":
        raise ContaminationError(f"eval source spec on train path: {source}")


def assert_eval_record(record: Mapping[str, object]) -> None:
    """Eval path may carry gold; it must still have an item_id."""
    if not str(record.get("item_id") or "").strip():
        raise ContaminationError("eval record missing item_id")
