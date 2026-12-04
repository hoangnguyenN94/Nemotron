from __future__ import annotations

from collections import Counter

from native_reasoning.eval.constants import (
    LOOP_CONSECUTIVE,
    LOOP_COVERAGE,
    LOOP_MIN_COUNT,
    LOOP_NGRAM,
    LOOP_SUFFIX_MAX_PERIOD,
    LOOP_SUFFIX_MIN_PERIOD,
    LOOP_SUFFIX_MIN_REPS,
    TOKEN_BUDGET,
)
from native_reasoning.eval.textnorm import tokenize_words
from native_reasoning.eval.types import ClosureResult, ThinkAnswerSplit


def _ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
    if len(words) < n:
        return []
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def _suffix_period_loop(
    words: list[str],
    *,
    min_period: int = LOOP_SUFFIX_MIN_PERIOD,
    max_period: int = LOOP_SUFFIX_MAX_PERIOD,
    min_reps: int = LOOP_SUFFIX_MIN_REPS,
) -> bool:
    """True when the tail is the same p-word window copied ``min_reps`` times."""
    n = len(words)
    if min_period < 1 or min_reps < 2 or n < min_period * min_reps:
        return False
    upper = min(max_period, n // min_reps)
    for period in range(min_period, upper + 1):
        unit = words[-period:]
        if all(words[n - (rep + 1) * period : n - rep * period] == unit for rep in range(1, min_reps)):
            return True
    return False


def is_loop(thinking: str, n: int = LOOP_NGRAM) -> bool:
    words = [w.lower() for w in tokenize_words(thinking)]
    grams = _ngrams(words, n)
    if not grams:
        return False
    counts = Counter(grams)
    top, freq = counts.most_common(1)[0]
    if freq >= LOOP_MIN_COUNT and (freq * n) / max(len(words), 1) >= LOOP_COVERAGE:
        return True
    run = 0
    prev: tuple[str, ...] | None = None
    for g in grams:
        if g == prev:
            run += 1
        else:
            run = 1
            prev = g
        if run >= LOOP_CONSECUTIVE:
            return True
    return _suffix_period_loop(words)


def check_closure(
    split: ThinkAnswerSplit,
    n_tokens: int | None = None,
    budget: int = TOKEN_BUDGET,
) -> ClosureResult:
    close = split.think_close_present
    hit_budget = n_tokens is not None and n_tokens >= budget
    if not close:
        truncated = n_tokens is None or hit_budget
    else:
        truncated = hit_budget and not split.answer_span
    loop = is_loop(split.thinking)
    closed = close and not truncated and not loop
    return ClosureResult(
        closed=closed,
        truncated=truncated,
        loop=loop,
        think_close_present=close,
    )
