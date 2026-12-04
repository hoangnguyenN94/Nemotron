from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from native_reasoning.data.dedup import DupHit, EvalTextIndex
from native_reasoning.data.hints import number_fidelity
from native_reasoning.eval.closure import is_loop
from native_reasoning.eval.constants import IN_LANGUAGE_THRESHOLD
from native_reasoning.eval.lid import score_thinking_language
from native_reasoning.eval.strip import strip_allowed_spans
from native_reasoning.eval.textnorm import has_devanagari, is_numeric_or_symbol


@dataclass(frozen=True)
class FilterDecision:
    accepted: bool
    reasons: tuple[str, ...]


def script_ok_vi(text: str) -> bool:
    remainder = strip_allowed_spans(text or "")
    if not remainder or is_numeric_or_symbol(remainder):
        return True
    if has_devanagari(remainder):
        return False
    for ch in remainder:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            return False
        if 0x0980 <= code <= 0x09FF:  # Bengali
            return False
        if 0xAC00 <= code <= 0xD7AF:  # Hangul
            return False
        if 0x3040 <= code <= 0x30FF:  # Kana
            return False
        if 0x4E00 <= code <= 0x9FFF:  # CJK
            return False
    return True


def accept_hint(
    *,
    question: str,
    hint: str,
    english_thinking: str,
    label: str,
    closed: bool,
    eval_ids: Iterable[str],
    item_id: str,
    index: EvalTextIndex | None = None,
    in_language_threshold: float = IN_LANGUAGE_THRESHOLD,
) -> FilterDecision:
    reasons: list[str] = []
    if item_id in set(eval_ids):
        reasons.append("eval_id")
    if index is not None:
        hit: DupHit | None = index.lookup(question)
        if hit is not None:
            reasons.append(f"eval_dup:{hit.eval_id}")
        hint_hit = index.lookup(hint)
        if hint_hit is not None:
            reasons.append(f"hint_eval_dup:{hint_hit.eval_id}")
    if not closed:
        reasons.append("not_closed")
    if is_loop(hint) or is_loop(english_thinking):
        reasons.append("loop")
    lid = score_thinking_language(hint, "vi", question=question, threshold=in_language_threshold)
    if not lid.in_language_95:
        reasons.append("thinking_lang")
    if not script_ok_vi(hint):
        reasons.append("script")
    if not number_fidelity(english_thinking, hint, label, question=question):
        reasons.append("number_fidelity")
    if not (hint or "").strip():
        reasons.append("empty_hint")
    return FilterDecision(accepted=not reasons, reasons=tuple(reasons))
