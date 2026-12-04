"""Drop translated rows that leak another script or still contain a source-language passage.

The target and source languages are arguments. Vietnamese is the default target
and English is the default source, which covers the Hindi STEM translation.
Greek letters stay, because they are math symbols. A same-script leak is a run
of source-language words in the question, not one fixed English sentence.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from native_reasoning.eval.lid import _EN_FUNCTION, _VI_STRONG, _VI_WEAK, _lang_for_char
from native_reasoning.eval.strip import strip_allowed_spans
from native_reasoning.eval.textnorm import (
    has_distinctive_vietnamese_diacritics,
    has_vietnamese_diacritics,
    strip_vietnamese_diacritics,
    tokenize_words,
)

TRANSLATED_FIELDS = ("question", "thinking", "output")
_MIN_SOURCE_WORDS = 8
_MIN_SOURCE_FUNCTION = 3
_ALWAYS_ALLOWED_SCRIPTS = frozenset({"el"})
_SCRIPT_FAMILY = {
    "ja": frozenset({"ja", "zh"}),
    "zh": frozenset({"zh"}),
    "ko": frozenset({"ko", "zh"}),
}


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text or "")


def _allowed_scripts(target: str) -> frozenset[str]:
    return _ALWAYS_ALLOWED_SCRIPTS | _SCRIPT_FAMILY.get(target, frozenset({target}))


def _target_word(word: str, target: str) -> bool:
    if target != "vi":
        return False
    if has_distinctive_vietnamese_diacritics(word):
        return True
    folded = strip_vietnamese_diacritics(word).lower()
    if folded in _VI_STRONG:
        return True
    return folded in _VI_WEAK and has_vietnamese_diacritics(word)


def _source_token(word: str, source: str) -> str:
    if source != "en":
        return ""
    letters = "".join(char for char in word if char.isalpha())
    if len(letters) < 2 or not letters.isascii() or not letters.isalpha():
        return ""
    return letters.lower()


def foreign_scripts(text: str, target: str) -> list[str]:
    """Scripts that belong to neither the target language nor math symbols."""
    allowed = _allowed_scripts(target)
    found: list[str] = []
    seen: set[str] = set()
    for char in strip_allowed_spans(text):
        if not char.isalpha():
            continue
        lang = _lang_for_char(char)
        if not lang or lang in allowed or lang in seen:
            continue
        seen.add(lang)
        found.append(lang)
    return found


def untranslated_question(text: str, *, source: str, target: str) -> bool:
    """True when the question is still mostly in the source language.

    A source-language run has to be long enough to be a passage, and source
    words have to outnumber target words. An English instruction wrapped around
    a translated question stays.
    """
    if source == target or source != "en" or target != "vi":
        return False
    source_words = 0
    target_words = 0
    run_words = 0
    run_function = 0
    long_run = False
    for word in tokenize_words(strip_allowed_spans(text)):
        if _target_word(word, target):
            target_words += 1
            run_words = 0
            run_function = 0
            continue
        token = _source_token(word, source)
        if not token:
            run_words = 0
            run_function = 0
            continue
        source_words += 1
        run_words += 1
        if token in _EN_FUNCTION:
            run_function += 1
        if run_words >= _MIN_SOURCE_WORDS and run_function >= _MIN_SOURCE_FUNCTION:
            long_run = True
    return long_run and source_words > target_words


def reject_reasons(
    row: Mapping[str, Any],
    *,
    target: str = "vi",
    source: str = "en",
    fields: tuple[str, ...] = TRANSLATED_FIELDS,
) -> list[str]:
    """Return stable reason codes. An empty list means the row stays."""
    target_code = str(row.get("language_code") or target).lower().split("-", 1)[0]
    source_code = source.lower().split("-", 1)[0]
    reasons: list[str] = []
    leaked: list[str] = []
    for field in fields:
        for lang in foreign_scripts(str(row.get(field) or ""), target_code):
            if lang not in leaked:
                leaked.append(lang)
    if leaked:
        reasons.append("foreign_script:" + ",".join(leaked))
    if untranslated_question(str(row.get("question") or ""), source=source_code, target=target_code):
        reasons.append("untranslated")
    return reasons


def rejected_ids(path: Path) -> set[str]:
    found: set[str] = set()
    if not path.is_file():
        return found
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            item = str(row.get("id") or "")
            if item:
                found.add(item)
    return found


def filter_translations(
    source_path: Path,
    rejected_path: Path,
    *,
    target: str = "vi",
    source_lang: str = "en",
) -> dict[str, int]:
    """Rewrite source_path in place. Newly rejected rows are merged into rejected_path."""
    source_path = Path(source_path)
    rejected_path = Path(rejected_path)
    kept_path = source_path.with_suffix(source_path.suffix + ".kept")
    fresh_path = rejected_path.with_suffix(rejected_path.suffix + ".new")
    counts: Counter[str] = Counter()
    already = rejected_ids(rejected_path)
    with source_path.open(encoding="utf-8") as incoming, kept_path.open("w", encoding="utf-8") as kept, fresh_path.open(
        "w", encoding="utf-8"
    ) as fresh:
        for line in incoming:
            raw = line.strip()
            if not raw:
                continue
            counts["seen"] += 1
            row = json.loads(raw)
            reasons = reject_reasons(row, target=target, source=source_lang)
            if not reasons:
                kept.write(raw + "\n")
                counts["kept"] += 1
                continue
            counts["rejected"] += 1
            for reason in reasons:
                counts[reason.split(":", 1)[0]] += 1
            item = str(row.get("id") or "")
            if item and item in already:
                continue
            marked = dict(row)
            marked["reject_reasons"] = reasons
            fresh.write(json.dumps(marked, ensure_ascii=False) + "\n")
            if item:
                already.add(item)
    kept_path.replace(source_path)
    with rejected_path.open("a", encoding="utf-8") as handle:
        handle.write(fresh_path.read_text(encoding="utf-8"))
    fresh_path.unlink(missing_ok=True)
    return dict(counts)
