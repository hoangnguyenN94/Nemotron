from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from native_reasoning.data.constants import HINT_MAX_CANDIDATES, HINT_STRATEGY, HINT_THINK_MAX_CHARS
from native_reasoning.eval.parser import normalize_mgsm_number, numeric_tokens, split_think_answer


@dataclass(frozen=True)
class HintCandidate:
    seed: int
    thinking: str
    parsed: str
    closed: bool
    raw: str


def agreeing_thinks(
    attempts: Sequence[dict],
    label: str,
) -> list[HintCandidate]:
    out: list[HintCandidate] = []
    for row in attempts:
        parsed = str(row.get("parsed_answer") or "")
        if parsed != str(label):
            continue
        thinking = str(row.get("thinking") or "")
        if not thinking:
            thinking = split_think_answer(str(row.get("raw_output") or "")).thinking
        out.append(
            HintCandidate(
                seed=int(row.get("seed") or 0),
                thinking=thinking.strip(),
                parsed=parsed,
                closed=bool(row.get("closed")),
                raw=str(row.get("raw_output") or ""),
            )
        )
    return out


def pick_source_trace(candidates: Sequence[HintCandidate]) -> HintCandidate | None:
    ranked = rank_hint_candidates(candidates)
    return ranked[0] if ranked else None


def rank_hint_candidates(
    candidates: Sequence[HintCandidate],
    *,
    max_chars: int = HINT_THINK_MAX_CHARS,
    limit: int = HINT_MAX_CANDIDATES,
) -> list[HintCandidate]:
    """Closed, mid-length traces first. Longest-first MT drops numbers."""
    usable = [c for c in candidates if (c.thinking or "").strip()]
    ranked = sorted(
        usable,
        key=lambda c: (not c.closed, len(c.thinking) > max_chars, len(c.thinking), -c.seed),
    )
    return ranked[: max(1, limit)] if ranked else []


def number_set(text: str) -> set[str]:
    out: set[str] = set()
    for tok in numeric_tokens(text or ""):
        norm = normalize_mgsm_number(tok)
        if norm:
            out.add(norm)
    return out


def number_fidelity(
    english: str,
    vietnamese: str,
    label: str | None = None,
    question: str | None = None,
) -> bool:
    """Keep givens the think used, and the label only if the think already stated it.

    Let Q, E, H be number sets of question, English think, and Vietnamese hint.
    1. If label ∈ E then label ∈ H (do not inject the answer if the think omitted it).
    2. (Q ∩ E) ⊆ H (problem givens the think touched must survive MT). Scratch
       numbers that appear only in the think are not required.
    """
    src = number_set(english)
    dst = number_set(vietnamese)
    if label:
        lab = normalize_mgsm_number(str(label))
        if lab and lab in src and lab not in dst:
            return False
    if question:
        givens = number_set(question) & src
        if not givens <= dst:
            return False
    return True


def strategy_a_hint(
    *,
    english_thinking: str,
    translated: str,
    label: str,
    seed: int,
    question: str | None = None,
) -> dict[str, object] | None:
    hint = (translated or "").strip()
    if not hint:
        return None
    if not number_fidelity(english_thinking, hint, label, question=question):
        return None
    return {
        "hint": hint,
        "hint_strategy": HINT_STRATEGY,
        "hint_source_seed": seed,
        "english_thinking": english_thinking,
    }
