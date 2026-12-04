from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    file = Path(path)
    if not file.is_file():
        return
    with file.open(encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                yield json.loads(raw)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(read_jsonl(path))


def load_attempts_for_hints(
    path: str | Path,
    item_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Drop raw traces when `thinking` is already stored — attempts.jsonl is hundreds of MB."""
    rows: list[dict[str, Any]] = []
    n_seen = 0
    for rec in read_jsonl(path):
        n_seen += 1
        item_id = str(rec.get("item_id") or "")
        if item_ids is not None and item_id not in item_ids:
            if n_seen % 10000 == 0:
                print(f"attempts_scan {n_seen} kept={len(rows)}", flush=True)
            continue
        thinking = str(rec.get("thinking") or "")
        row = {
            "item_id": rec.get("item_id"),
            "seed": rec.get("seed"),
            "thinking": thinking,
            "parsed_answer": rec.get("parsed_answer"),
            "closed": rec.get("closed"),
        }
        if not thinking.strip():
            row["raw_output"] = rec.get("raw_output") or ""
        rows.append(row)
        if n_seen % 10000 == 0:
            print(f"attempts_scan {n_seen} kept={len(rows)}", flush=True)
    print(f"attempts_scan done n={n_seen} kept={len(rows)}", flush=True)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(dest)
    return n


def append_jsonl(path: str | Path, row: Mapping[str, Any]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
