"""English-to-Vietnamese translation for Nemotron-SFT-Multilingual Hindi rows.

The Hindi release keeps the seed reasoning in ``reasoning_content`` and
replaces the prompt and the final answer with Hindi. This module packs those
rows, restores the English prompt and answer when a seed trace matches, and
translates the three English fields.

Translation reuses the training-corpus prompts, blank-line chunks, and the
number / LaTeX / option audits. A failed audit gets one post-edit call, the
same role as the STEM post-edit on the Multilingual-v2 release. The default
path does not import NeMo Curator.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from native_reasoning.data.answer_cue import rewrite_answer_cue
from native_reasoning.data.l2_synth import (
    translation_chunks,
    translation_problems,
    translation_prompt,
)
from native_reasoning.data.mt_audit import option_letters
from native_reasoning.data.translate import EndpointTranslator

HI_REPO = "nvidia/Nemotron-SFT-Multilingual-v2"
HI_FILES: tuple[tuple[str, str], ...] = (
    ("stem", "ultra-v3_stem_hi_translated_postedit_final.jsonl"),
    ("math", "ultra-v3_math_hi_translated_final.jsonl"),
    ("code", "ultra-v3_code_hi_translated_final.jsonl"),
)
SCIENCE_SOURCE = "nvidia/Nemotron-Science-v1"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
ENDPOINTS = (
    "http://dsv41-flash-2nd-zcxc-0.dsv41-flash-2nd-zcxc-job-svc:8000/v1",
    "http://dsv41-flash-2nd-zcxc-1.dsv41-flash-2nd-zcxc-job-svc:8000/v1",
)

# Pilot buckets. Longer traces exercise chunking; the very long code traces
# stay out of the 30-row review.
_PILOT_CAPS = {"short": 12, "mid": 12, "long": 8}
_PILOT_TAKE = {"short": 10, "mid": 10, "long": 10}


def reasoning_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _message(messages: list[Any], role: str) -> dict[str, Any]:
    for message in messages:
        if isinstance(message, dict) and message.get("role") == role:
            return message
    return {}


def pack_hi_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Keep the Hindi prompt and answer, and the English reasoning trace."""
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    user = _message(messages, "user")
    assistant = _message(messages, "assistant")
    question = str(user.get("content") or "").strip()
    output = str(assistant.get("content") or "").strip()
    thinking = str(assistant.get("reasoning_content") or "").strip()
    uid = str(row.get("uuid") or "").strip()
    if not uid or not question or not thinking:
        return None
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return {
        "id": uid,
        "uuid": uid,
        "domain": str(metadata.get("domain") or "").strip(),
        "source_category": str(metadata.get("source category") or "").strip(),
        "license": str(metadata.get("license") or row.get("license") or "").strip(),
        "hi_input": question,
        "hi_output": output,
        "original_thinking": thinking,
        "original_question": "",
        "original_output": "",
        "seed_uuid": "",
        "seed_source": "",
        "source": HI_REPO,
        "subset": f"{metadata.get('domain') or 'hi'}_hi",
    }


def index_science_reasoning(path: str | Path) -> dict[str, tuple[str, str, str]]:
    """Map a reasoning digest to ``(seed uuid, English prompt, English answer)``."""
    index: dict[str, tuple[str, str, str]] = {}
    file = Path(path)
    with file.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages") or []
            if not isinstance(messages, list):
                continue
            user = _message(messages, "user")
            assistant = _message(messages, "assistant")
            thinking = str(assistant.get("reasoning_content") or "")
            prompt = str(user.get("content") or "").strip()
            answer = str(assistant.get("content") or "").strip()
            if not thinking.strip() or not prompt or not answer:
                continue
            digest = reasoning_digest(thinking)
            if digest in index:
                continue
            index[digest] = (str(row.get("uuid") or ""), prompt, answer)
    return index


def attach_english_seed(
    record: dict[str, Any],
    index: Mapping[str, tuple[str, str, str]],
    *,
    seed_source: str = SCIENCE_SOURCE,
) -> bool:
    """Fill English prompt and answer when the reasoning trace matches a seed row."""
    found = index.get(reasoning_digest(str(record.get("original_thinking") or "")))
    if found is None:
        return False
    seed_uuid, prompt, answer = found
    if not prompt or not answer:
        return False
    record["original_question"] = prompt
    record["original_output"] = answer
    record["seed_uuid"] = seed_uuid
    record["seed_source"] = seed_source
    return True


def english_ready(record: Mapping[str, Any]) -> bool:
    return all(
        str(record.get(key) or "").strip()
        for key in ("original_question", "original_thinking", "original_output")
    )


def pilot_bucket(thinking_chars: int) -> str | None:
    if thinking_chars < 4000:
        return "short"
    if thinking_chars < 12000:
        return "mid"
    if thinking_chars <= 30000:
        return "long"
    return None


class PilotPicker:
    """Spread restored STEM rows across short, medium, and long traces."""

    def __init__(self) -> None:
        self.buckets: dict[str, list[dict[str, Any]]] = {name: [] for name in _PILOT_CAPS}
        self.joined = 0

    def consider(self, record: Mapping[str, Any]) -> None:
        if not english_ready(record):
            return
        bucket = pilot_bucket(len(str(record.get("original_thinking") or "")))
        if bucket is None:
            return
        self.joined += 1
        group = self.buckets[bucket]
        item = dict(record)
        cap = _PILOT_CAPS[bucket]
        if len(group) < cap:
            group.append(item)
            return
        if self.joined % 25 == 0:
            group[self.joined % len(group)] = item

    def rows(self) -> list[dict[str, Any]]:
        chosen: list[dict[str, Any]] = []
        for name, take in _PILOT_TAKE.items():
            chosen.extend(self.buckets[name][:take])
        if len(chosen) >= 30:
            return chosen[:30]
        seen = {row["id"] for row in chosen}
        for group in self.buckets.values():
            for row in group:
                if row["id"] in seen:
                    continue
                chosen.append(row)
                seen.add(row["id"])
                if len(chosen) == 30:
                    return chosen
        return chosen


def iter_hi_lines(handle: Iterator[bytes]) -> Iterator[dict[str, Any]]:
    pending = b""
    for chunk in handle:
        if not chunk:
            continue
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            if not line.strip():
                continue
            yield json.loads(line)
    if pending.strip():
        yield json.loads(pending)


# Hindi renders the quoted format label as उत्तर:. Vietnamese uses the same
# slot with Đáp án:, and the option letter stays.
_LABEL_RULE = "Translate the format label Answer: as Đáp án:. Keep the option letter and any \\boxed{} exactly."
_TRA_LOI_CUE = re.compile(r"(?<![A-Za-zÀ-ỹ])Trả lời(\s*[:：])")


def localize_answer_label(text: str) -> str:
    """Put the format cue in Vietnamese. Letters and boxed forms stay."""
    rewritten, _ = rewrite_answer_cue(text or "")
    return _TRA_LOI_CUE.sub(lambda match: f"Đáp án{match.group(1)}", rewritten)


def field_prompt(kind: str, text: str, language: str) -> str:
    base = translation_prompt(kind, text, language)
    head, sep, body = base.partition("\n\n")
    return f"{head} {_LABEL_RULE}{sep}{body}"


def repair_prompt(kind: str, source: str, translated: str, problems: list[str], language: str) -> str:
    extra = " Do not add a final-answer line." if kind == "think" else ""
    return (
        f"The {language} translation below failed these checks: {', '.join(problems)}. "
        "Rewrite the translation so every number, LaTeX command, code fence, and option letter "
        f"from the source is kept.{extra} {_LABEL_RULE} "
        "Do not add an explanation. Return only the corrected translation.\n\n"
        f"Source:\n{source}\n\n"
        f"Translation:\n{translated}"
    )


def _piece_problems(kind: str, source: str, translated: str) -> list[str]:
    problems = translation_problems(source, translated, min_ratio=0.4 if kind == "think" else None)
    if kind == "think" and "options" in problems:
        # Reasoning mentions the same letter many times, and a line like "H."
        # is not a choice list. Keep the row when every source letter still appears.
        if set(option_letters(source)) <= set(option_letters(translated)):
            problems = [item for item in problems if item != "options"]
    return problems


def translate_field(
    translator: EndpointTranslator,
    text: str,
    *,
    kind: str,
    language: str,
) -> tuple[str, bool]:
    """Translate one English field. One post-edit call repairs a failed chunk."""
    pieces = translation_chunks(text)
    translated_pieces: list[str] = []
    edited = False
    for piece in pieces:
        translated = translator.translate(piece, prompt=field_prompt(kind, piece, language))
        problems = _piece_problems(kind, piece, translated)
        if problems:
            translated = translator.translate(
                piece,
                prompt=repair_prompt(kind, piece, translated, problems, language),
            )
            edited = True
            problems = _piece_problems(kind, piece, translated)
            if problems:
                raise ValueError(f"{kind} translation failed checks: {','.join(problems)}")
        translated_pieces.append(translated)
    joined = "\n\n".join(part for part in translated_pieces if part)
    problems = _piece_problems(kind, text, joined)
    if problems and len(text) <= 6000:
        joined = translator.translate(text, prompt=repair_prompt(kind, text, joined, problems, language))
        edited = True
        problems = _piece_problems(kind, text, joined)
    if problems:
        raise ValueError(f"{kind} translation failed checks: {','.join(problems)}")
    if not joined.strip():
        raise ValueError("translation returned an empty field")
    return localize_answer_label(joined), edited


def translate_english_row(
    translator: EndpointTranslator,
    record: Mapping[str, Any],
    *,
    language: str = "Vietnamese",
) -> dict[str, Any]:
    """Translate English prompt, reasoning, and answer. Hindi fields stay as reference."""
    if not english_ready(record):
        raise ValueError("row is missing the English prompt, reasoning, or answer")
    question, edit_question = translate_field(
        translator,
        str(record["original_question"]),
        kind="question",
        language=language,
    )
    thinking, edit_thinking = translate_field(
        translator,
        str(record["original_thinking"]),
        kind="think",
        language=language,
    )
    output, edit_output = translate_field(
        translator,
        str(record["original_output"]),
        kind="output",
        language=language,
    )
    translated = dict(record)
    translated.update(
        {
            "question": question,
            "thinking": thinking,
            "output": output,
            "language": language,
            "language_code": "vi",
            "translator": MODEL,
            "post_edit_question": edit_question,
            "post_edit_thinking": edit_thinking,
            "post_edit_output": edit_output,
        }
    )
    return translated
