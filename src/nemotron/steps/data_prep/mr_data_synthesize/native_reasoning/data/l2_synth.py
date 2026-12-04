"""Tiny Aya-style synthesize pipeline: generate a trace, then translate it.

Generation sends the seed question to the model and splits the completion into
reasoning and answer. On multi-model hosts the reasoning channel is requested
with ``reasoning_effort=high``; local OpenAI-compatible servers get
``enable_thinking``. Translation runs separately with thinking off, one call
per field, and keeps the source text in ``original_*``.

The same two fields can be produced with NeMo Data Designer. That path stores
message content rather than ``reasoning_content``, so it asks for a structured
object. See ``configs/l2_synth_data_designer.yaml``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import date
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from native_reasoning.data.io import append_jsonl, read_jsonl
from native_reasoning.data.mt_audit import latex_ok, numbers_ok, options_ok
from native_reasoning.data.translate import EndpointTranslator
from native_reasoning.eval.endpoint import is_multi_model_host
from native_reasoning.eval.lid import default_detector
from native_reasoning.eval.parser import split_think_answer

DEFAULT_MODEL = "nvidia/moonshotai/kimi-k3.1-pro"
DEFAULT_MODEL_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
GEN_TEMPERATURE = 0.6
GEN_TOP_P = 1.0
GEN_MAX_TOKENS = 8192
KIMI_TOP_P = 0.95

LANGUAGE_NAMES = {
    "vi": "Vietnamese",
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "th": "Thai",
    "id": "Indonesian",
    "hi": "Hindi",
    "ar": "Arabic",
    "ru": "Russian",
}

_COPY_FIELDS = ("source", "subset", "category")
_QUESTION_KEYS = ("original_question", "question", "inputs", "prompt")


def load_env_file(path: str | Path) -> None:
    """Load KEY=VALUE lines. Existing environment variables stay as they are."""
    file = Path(path)
    if not file.is_file():
        return
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_project_env() -> None:
    load_env_file(Path(__file__).resolve().parents[2] / ".env")


def language_name(code: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit.strip()
    base = (code or "").lower().split("-", 1)[0]
    try:
        return LANGUAGE_NAMES[base]
    except KeyError as exc:
        raise ValueError(f"unknown language code {code!r}; pass language_name") from exc


def catalog_model_id(model: str, endpoint: Any) -> str:
    """Use the id this host actually serves.

    integrate.api.nvidia.com lists Kimi as ``moonshotai/kimi-k3.1-pro``.
    The ``nvidia/`` prefix is rejected there with HTTP 404.
    """
    name = (model or "").strip()
    base = getattr(endpoint, "base_url", "") if endpoint is not None else ""
    host = urlparse(str(base)).netloc.lower()
    if "nvidia.com" in host and name.startswith("nvidia/moonshotai/"):
        return name[len("nvidia/") :]
    return name


def _is_aga_gateway(endpoint: Any) -> bool:
    """True for the internal AGA gateway (plain HTTP on a private IP)."""
    if endpoint is None:
        return False
    host = (urlparse(str(getattr(endpoint, "base_url", "") or "")).hostname or "").lower()
    if host in {"", "localhost", "127.0.0.1", "::1"}:
        return False
    parts = host.split(".")
    if len(parts) != 4 or not all(part.isdigit() for part in parts):
        return False
    first, second = int(parts[0]), int(parts[1])
    if first == 10 or (first == 192 and second == 168):
        return True
    return first == 172 and 16 <= second <= 31


def is_kimi(model: str) -> bool:
    name = (model or "").lower()
    return "kimi-k3" in name or "kimi-k3.1" in name or "kimi-k3_1" in name


def generation_sampling(model: str, *, temperature: float | None = None, max_tokens: int | None = None) -> dict[str, float | int]:
    return {
        "temperature": GEN_TEMPERATURE if temperature is None else float(temperature),
        "top_p": KIMI_TOP_P if is_kimi(model) else GEN_TOP_P,
        "max_tokens": GEN_MAX_TOKENS if max_tokens is None else int(max_tokens),
    }


def generation_extra(model: str, endpoint: Any, *, reasoning_format: str = "native") -> dict[str, Any] | None:
    """Request a reasoning channel without the flags Kimi rejects.

    Kimi rejects ``reasoning_effort`` together with ``enable_thinking=false``.
    Multi-model hosts (NVIDIA, OpenAI) also reject vLLM ``chat_template_kwargs``,
    so those hosts use ``reasoning_effort`` only.
    """
    if reasoning_format not in {"json", "native"}:
        raise ValueError(f"unknown reasoning_format {reasoning_format!r}")
    extra: dict[str, Any] = {}
    multi = endpoint is not None and is_multi_model_host(endpoint)
    if _is_aga_gateway(endpoint):
        # AGA expects reasoning effort inside chat_template_kwargs, not enable_thinking.
        effort = "low" if reasoning_format == "json" else "high"
        return {"chat_template_kwargs": {"reasoning_effort": effort}}
    if reasoning_format == "json":
        if is_kimi(model):
            extra["reasoning_effort"] = "low"
        if not multi:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        return extra or None
    if is_kimi(model):
        extra["reasoning_effort"] = "high"
    if not multi:
        extra["chat_template_kwargs"] = {"enable_thinking": True}
    return extra or None


_TRANSLATE_KEEP = (
    "Translate ordinary words, quoted sentences, and unit words such as 'per hour' or 'minutes'. "
    "Keep proper names, numbers as digits, symbols, LaTeX, code, and option letters exactly as written. "
    "If the source has the label Answer:, render it as Đáp án: and keep the option letter. "
    "Do not use Answer: or Trả lời:."
)


def translation_prompt(kind: str, text: str, language: str) -> str:
    if kind == "think":
        instruction = (
            f"Translate the following reasoning into {language}. {_TRANSLATE_KEEP} "
            "Do not add a new final-answer line. If one is already present, translate its label as Đáp án:. "
            "Return only the translation."
        )
    elif kind == "output":
        instruction = (
            f"Translate the following answer into {language}. "
            "Translate every sentence. Do not summarize. "
            f"{_TRANSLATE_KEEP} Return only the translation."
        )
    else:
        instruction = (
            f"Translate the following question into {language}. "
            "Translate every sentence. Do not summarize. "
            f"{_TRANSLATE_KEEP} Return only the translation."
        )
    return f"{instruction}\n\n{text}"


def json_generation_prompt(question: str) -> str:
    return (
        "Solve the question. Return a JSON object with two string fields:\n"
        '- "reasoning": the step-by-step solution in the same language as the question\n'
        '- "output": the final answer only\n'
        "Return only the JSON object.\n\n"
        f"Question:\n{question}"
    )


_ANALYSIS_MARK = "<|channel|>analysis<|message|>"
_FINAL_MARK = "<|channel|>final<|message|>"
_HARMONY_STOPS = ("<|return|>", "<|call|>", "<|end|>", "<|start|>assistant")


def harmony_prompt(question: str, *, reasoning_effort: str = "high", today: str | None = None) -> str:
    """Render one gpt-oss Harmony prompt that ends where the assistant continues."""
    current = today or date.today().isoformat()
    return (
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
        "Knowledge cutoff: 2024-06\n"
        f"Current date: {current}\n\n"
        f"Reasoning: {reasoning_effort}\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        f"<|start|>user<|message|>{question}<|end|><|start|>assistant"
    )


def _cut_harmony(text: str) -> str:
    blob = text or ""
    cut_at = len(blob)
    for marker in _HARMONY_STOPS:
        found = blob.find(marker)
        if found >= 0:
            cut_at = min(cut_at, found)
    return blob[:cut_at].strip()


def parse_harmony_trace(text: str) -> tuple[str, str]:
    """Split a gpt-oss completion into the analysis channel and the final channel."""
    blob = text or ""
    analysis_at = blob.find(_ANALYSIS_MARK)
    final_at = blob.find(_FINAL_MARK)
    if analysis_at < 0 or final_at < 0 or final_at <= analysis_at:
        raise ValueError("generation did not return reasoning and output")
    thinking = _cut_harmony(blob[analysis_at + len(_ANALYSIS_MARK) : final_at])
    output = _cut_harmony(blob[final_at + len(_FINAL_MARK) :])
    if not thinking or not output:
        raise ValueError("generation did not return reasoning and output")
    return thinking, output


def generate_harmony_trace(
    client: Any,
    question: str,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str = "high",
) -> tuple[str, str]:
    """Generate reasoning and answer on a gpt-oss ``/v1/completions`` endpoint."""
    completion = client.complete(
        [{"role": "user", "content": harmony_prompt(question, reasoning_effort=reasoning_effort)}],
        temperature=GEN_TEMPERATURE if temperature is None else float(temperature),
        top_p=GEN_TOP_P if top_p is None else float(top_p),
        max_tokens=GEN_MAX_TOKENS if max_tokens is None else int(max_tokens),
        extra={
            "stop": ["<|return|>", "<|call|>"],
            "skip_special_tokens": False,
            "include_stop_str_in_output": True,
        },
    )
    if getattr(completion, "finish_reason", None) == "length":
        raise ValueError("generation hit the token limit")
    return parse_harmony_trace(completion.text)


def parse_generated(text: str, *, reasoning_format: str = "native") -> tuple[str, str]:
    if reasoning_format == "json":
        parsed = _load_trace_json(text)
        if parsed is not None:
            return parsed
        raise ValueError("generation did not return reasoning and output")
    split = split_think_answer(text or "")
    thinking = split.thinking.strip()
    answer = split.answer_span.strip()
    if split.think_close_present and thinking and answer:
        return thinking, answer
    parsed = _load_trace_json(text)
    if parsed is not None:
        return parsed
    raise ValueError("generation did not return reasoning and output")


def _load_trace_json(text: str) -> tuple[str, str] | None:
    blob = (text or "").strip()
    start = blob.find("{")
    end = blob.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(blob[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    reasoning = str(obj.get("reasoning") or obj.get("thinking") or "").strip()
    output = str(obj.get("output") or obj.get("answer") or "").strip()
    if not reasoning or not output:
        return None
    return reasoning, output


def seed_question(row: Mapping[str, Any]) -> str:
    for key in _QUESTION_KEYS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def seed_id(row: Mapping[str, Any], index: int) -> str:
    for key in ("id", "item_id", "prompt_id"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return f"row-{index:06d}"


def errors_path(out: str | Path) -> Path:
    dest = Path(out)
    return dest.with_name(dest.stem + ".errors.jsonl")


def _stage_complete(row: Mapping[str, Any], stage: str) -> bool:
    if stage == "generate":
        return bool(str(row.get("original_thinking") or "").strip() and str(row.get("original_output") or "").strip())
    if stage == "translate":
        return bool(str(row.get("question") or "").strip() and str(row.get("thinking") or "").strip() and str(row.get("output") or "").strip())
    return _stage_complete(row, "generate") and _stage_complete(row, "translate")


def _completed_ids(path: Path, stage: str) -> set[str]:
    done: set[str] = set()
    for row in read_jsonl(path):
        if _stage_complete(row, stage):
            done.add(str(row.get("id")))
    return done


def _base_record(row: Mapping[str, Any], *, index: int, language_code: str, language: str) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": seed_id(row, index),
        "language": language,
        "language_code": language_code,
        "domain": str(row.get("domain") or row.get("category") or "general"),
    }
    for key in _COPY_FIELDS:
        value = row.get(key)
        if value not in (None, ""):
            rec[key] = value
    return rec


def generate_trace(
    client: Any,
    question: str,
    *,
    model: str,
    reasoning_format: str = "native",
    temperature: float | None = None,
    max_tokens: int | None = None,
    session_id: str | None = None,
) -> tuple[str, str]:
    sampling = generation_sampling(model, temperature=temperature, max_tokens=max_tokens)
    if reasoning_format == "json":
        user = json_generation_prompt(question)
    elif reasoning_format == "native":
        user = question
    else:
        raise ValueError(f"unknown reasoning_format {reasoning_format!r}")
    call_kwargs: dict[str, Any] = {
        "temperature": float(sampling["temperature"]),
        "top_p": float(sampling["top_p"]),
        "max_tokens": int(sampling["max_tokens"]),
        "extra": generation_extra(model, getattr(client, "endpoint", None), reasoning_format=reasoning_format),
    }
    if session_id and _is_aga_gateway(getattr(client, "endpoint", None)):
        call_kwargs["headers"] = {"X-Session-ID": session_id}
    completion = client.complete([{"role": "user", "content": user}], **call_kwargs)
    return parse_generated(completion.text, reasoning_format=reasoning_format)


_TRANSLATE_CHUNK = 6000


def in_target_language(text: str, language_code: str) -> bool:
    """True only when the detector positively identifies the target language."""
    code = (language_code or "").lower().split("-", 1)[0]
    if not code or not (text or "").strip():
        return False
    return default_detector().detect(text) == code


def translation_problems(source: str, translated: str, *, min_ratio: float | None = None) -> list[str]:
    problems: list[str] = []
    if not (translated or "").strip():
        problems.append("empty")
        return problems
    if not numbers_ok(source, translated):
        problems.append("numbers")
    if not latex_ok(source, translated):
        problems.append("latex")
    if not options_ok(source, translated):
        problems.append("options")
    if (source or "").count("```") != translated.count("```"):
        problems.append("code_fence")
    if (
        min_ratio is not None
        and len(source) >= 400
        and len(translated) < min_ratio * len(source)
    ):
        problems.append("short")
    return problems


def translation_chunks(text: str, limit: int = _TRANSLATE_CHUNK) -> list[str]:
    """Split a long reasoning trace on blank lines so one call stays bounded."""
    blob = text or ""
    if len(blob) <= limit:
        return [blob]
    parts: list[str] = []
    buf: list[str] = []
    size = 0
    for para in blob.split("\n\n"):
        addition = len(para) if not buf else len(para) + 2
        if buf and size + addition > limit:
            parts.append("\n\n".join(buf))
            buf = [para]
            size = len(para)
        else:
            buf.append(para)
            size += addition
    if buf:
        parts.append("\n\n".join(buf))
    out: list[str] = []
    for part in parts:
        if len(part) <= limit:
            out.append(part)
        else:
            out.extend(part[i : i + limit] for i in range(0, len(part), limit))
    return out or [blob]


def _translate_field(
    translator: EndpointTranslator,
    text: str,
    *,
    kind: str,
    language: str,
    language_code: str,
    skip_in_language: bool,
    audit: bool,
) -> str:
    if skip_in_language and in_target_language(text, language_code):
        return text
    pieces = translation_chunks(text)
    translated_pieces: list[str] = []
    for piece in pieces:
        translated_pieces.append(
            translator.translate(
                piece,
                kind="think" if kind == "think" else "prompt",
                prompt=translation_prompt(kind, piece, language),
            )
        )
    translated = "\n\n".join(part for part in translated_pieces if part)
    if audit:
        problems = translation_problems(text, translated, min_ratio=0.4 if kind == "think" else None)
        if problems:
            raise ValueError(f"{kind} translation failed checks: {','.join(problems)}")
    if not translated.strip():
        raise ValueError("translation returned an empty field")
    return translated


def translate_trace(
    translator: EndpointTranslator,
    *,
    question: str,
    thinking: str,
    output: str,
    language: str,
    language_code: str = "vi",
    skip_in_language: bool = False,
    audit: bool = False,
) -> tuple[str, str, str]:
    translated_question = _translate_field(
        translator,
        question,
        kind="question",
        language=language,
        language_code=language_code,
        skip_in_language=skip_in_language,
        audit=audit,
    )
    translated_thinking = _translate_field(
        translator,
        thinking,
        kind="think",
        language=language,
        language_code=language_code,
        skip_in_language=skip_in_language,
        audit=audit,
    )
    translated_output = _translate_field(
        translator,
        output,
        kind="output",
        language=language,
        language_code=language_code,
        skip_in_language=skip_in_language,
        audit=audit,
    )
    return translated_question, translated_thinking, translated_output


def _synthesize_one(
    row: Mapping[str, Any],
    *,
    index: int,
    stage: str,
    language_code: str,
    language: str,
    generator: Any | None,
    translator: EndpointTranslator | None,
    generator_model: str,
    translator_model: str,
    reasoning_format: str,
    temperature: float | None,
    max_tokens: int | None,
    skip_in_language: bool,
    audit_translation: bool,
) -> dict[str, Any]:
    rec = _base_record(row, index=index, language_code=language_code, language=language)
    try:
        question = seed_question(row)
        if not question:
            raise ValueError("seed row has no question")
        if stage in {"generate", "both"}:
            if generator is None:
                raise ValueError("generation requires a client")
            thinking, output = generate_trace(
                generator,
                question,
                model=generator_model,
                reasoning_format=reasoning_format,
                temperature=temperature,
                max_tokens=max_tokens,
                session_id=str(rec["id"]),
            )
            rec.update(
                {
                    "original_question": question,
                    "original_thinking": thinking,
                    "original_output": output,
                    "generator": generator_model,
                    "reasoning_format": reasoning_format,
                }
            )
        else:
            thinking = str(row.get("original_thinking") or "").strip()
            output = str(row.get("original_output") or "").strip()
            if not thinking or not output:
                raise ValueError("translate stage requires original_thinking and original_output")
            rec.update(
                {
                    "original_question": question,
                    "original_thinking": thinking,
                    "original_output": output,
                    "generator": row.get("generator") or generator_model,
                    "reasoning_format": row.get("reasoning_format") or reasoning_format,
                }
            )
        if stage in {"translate", "both"}:
            if language_code.lower().split("-", 1)[0] == "en":
                translated = (rec["original_question"], rec["original_thinking"], rec["original_output"])
                translator_name = "identity"
            else:
                if translator is None:
                    raise ValueError("translation requires a client")
                translated = translate_trace(
                    translator,
                    question=rec["original_question"],
                    thinking=rec["original_thinking"],
                    output=rec["original_output"],
                    language=language,
                    language_code=language_code,
                    skip_in_language=skip_in_language,
                    audit=audit_translation,
                )
                translator_name = translator_model
            rec["question"], rec["thinking"], rec["output"] = translated
            rec["translator"] = translator_name
        return rec
    except Exception as exc:  # noqa: BLE001 — one bad row must not stop the batch
        return {"id": rec["id"], "error": str(exc), "stage": stage}


def run_l2_synth(
    seeds: Sequence[Mapping[str, Any]],
    *,
    out: str | Path,
    stage: str = "both",
    language_code: str = "vi",
    language_name_override: str | None = None,
    generator: Any | None = None,
    translator_client: Any | None = None,
    generator_model: str = DEFAULT_MODEL,
    translator_model: str | None = None,
    reasoning_format: str = "native",
    concurrency: int = 8,
    max_samples: int | None = None,
    resume: bool = True,
    temperature: float | None = None,
    max_tokens: int | None = None,
    translate_temperature: float | None = None,
    translate_top_p: float | None = None,
    skip_in_language: bool = False,
    audit_translation: bool = False,
) -> dict[str, int]:
    if stage not in {"generate", "translate", "both"}:
        raise ValueError(f"unknown stage {stage!r}")
    if reasoning_format not in {"native", "json"}:
        raise ValueError(f"unknown reasoning_format {reasoning_format!r}")
    target = language_name(language_code, language_name_override)
    mt_model = translator_model or generator_model
    dest = Path(out)
    rows = list(seeds)
    if max_samples is not None:
        rows = rows[: max(0, int(max_samples))]
    done = _completed_ids(dest, stage) if resume else set()
    pending = [(index, row) for index, row in enumerate(rows) if seed_id(row, index) not in done]
    translator = None
    if stage in {"translate", "both"} and language_code.lower().split("-", 1)[0] != "en":
        translator = EndpointTranslator(
            translator_client if translator_client is not None else generator,
            model=mt_model,
            temperature=translate_temperature,
            top_p=translate_top_p,
            max_tokens=max_tokens if max_tokens is not None else GEN_MAX_TOKENS,
        )
    n_written = 0
    n_errors = 0
    err_dest = errors_path(dest)

    def work(item: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
        index, row = item
        return _synthesize_one(
            row,
            index=index,
            stage=stage,
            language_code=language_code,
            language=target,
            generator=generator,
            translator=translator,
            generator_model=generator_model,
            translator_model=mt_model,
            reasoning_format=reasoning_format,
            temperature=temperature,
            max_tokens=max_tokens,
            skip_in_language=skip_in_language,
            audit_translation=audit_translation,
        )

    if pending:
        workers = max(1, int(concurrency))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, item) for item in pending]
            for fut in as_completed(futures):
                rec = fut.result()
                if rec.get("error"):
                    append_jsonl(err_dest, rec)
                    n_errors += 1
                else:
                    append_jsonl(dest, rec)
                    n_written += 1
                print(f"l2-synth written={n_written} errors={n_errors} id={rec.get('id')}", flush=True)
    summary = {
        "input": len(rows),
        "skipped": len(rows) - len(pending),
        "written": n_written,
        "errors": n_errors,
    }
    print(
        f"l2-synth done input={summary['input']} skipped={summary['skipped']} "
        f"written={summary['written']} errors={summary['errors']}",
        flush=True,
    )
    return summary
