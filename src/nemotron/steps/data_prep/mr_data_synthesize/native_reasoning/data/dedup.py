from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from pathlib import Path

from native_reasoning.data.constants import COPY_WINDOW, JACCARD_DUP, NUMERIC_EVAL_SOURCES
from native_reasoning.eval.sources import iter_source_records
from native_reasoning.eval.textnorm import normalize_for_copy, tokenize_words


@dataclass(frozen=True)
class DupHit:
    eval_id: str
    source: str
    reason: str


class EvalTextIndex:
    """Near-dup index of frozen eval questions against GSM8K-train-vi."""

    def __init__(self) -> None:
        self.exact: dict[str, DupHit] = {}
        self.windows: dict[str, DupHit] = {}
        self.token_sets: list[tuple[DupHit, frozenset[str]]] = []

    def add(self, item_id: str, source: str, question: str, *, numeric: bool) -> None:
        hit = DupHit(item_id, source, "exact")
        norm = normalize_for_copy(question)
        if norm:
            self.exact.setdefault(norm, hit)
        if not numeric:
            return
        tokens = tuple(norm.split())
        if len(tokens) >= COPY_WINDOW:
            for i in range(0, len(tokens) - COPY_WINDOW + 1):
                window = " ".join(tokens[i : i + COPY_WINDOW])
                self.windows.setdefault(window, DupHit(item_id, source, "copy_window"))
        token_set = frozenset(tokenize_words(norm))
        if len(token_set) >= 6:
            self.token_sets.append((DupHit(item_id, source, "jaccard"), token_set))

    def lookup(self, question: str) -> DupHit | None:
        norm = normalize_for_copy(question)
        if not norm:
            return None
        hit = self.exact.get(norm)
        if hit is not None:
            return hit
        tokens = tuple(norm.split())
        if len(tokens) >= COPY_WINDOW:
            for i in range(0, len(tokens) - COPY_WINDOW + 1):
                window = " ".join(tokens[i : i + COPY_WINDOW])
                found = self.windows.get(window)
                if found is not None:
                    return found
        query = frozenset(tokenize_words(norm))
        if len(query) < 6:
            return None
        best: DupHit | None = None
        best_score = 0.0
        for hit, other in self.token_sets:
            inter = len(query & other)
            if inter == 0:
                continue
            union = len(query | other)
            score = inter / union if union else 0.0
            if score >= JACCARD_DUP and score > best_score:
                best = hit
                best_score = score
        return best


def build_eval_index(
    data_root: str | Path,
    sources: Sequence[str] | None = None,
) -> EvalTextIndex:
    index = EvalTextIndex()
    root = Path(data_root)
    wanted = tuple(sources) if sources is not None else NUMERIC_EVAL_SOURCES + ("mmlu_prox_vi", "vmlu")
    numeric = set(NUMERIC_EVAL_SOURCES)
    for source in wanted:
        try:
            rows = list(iter_source_records(root, source))
        except (FileNotFoundError, ValueError):
            continue
        for rec in rows:
            index.add(rec.item_id, rec.source, rec.question, numeric=source in numeric)
    return index


def drop_reason(
    item_id: str,
    question: str,
    *,
    eval_ids: Iterable[str],
    index: EvalTextIndex | None,
    skip_reasons: Iterable[str] = (),
) -> DupHit | None:
    blocked = set(eval_ids)
    skip = {str(r) for r in skip_reasons}
    if item_id in blocked:
        hit = DupHit(item_id, "eval_ids", "eval_id")
        return None if hit.reason in skip else hit
    if index is None:
        return None
    hit = index.lookup(question)
    if hit is not None and hit.reason in skip:
        return None
    return hit
