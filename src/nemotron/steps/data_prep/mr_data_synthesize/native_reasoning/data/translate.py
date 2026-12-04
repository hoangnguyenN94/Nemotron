from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Protocol

from native_reasoning.data.constants import (
    PROMPT_TRANSLATE_PROMPT,
    QUESTION_TRANSLATE_PROMPT,
    THINK_TRANSLATE_PROMPT,
    TRANSLATE_SAMPLING,
    TRANSLATE_THINK_SAMPLING,
)
from native_reasoning.eval.endpoint import is_multi_model_host, is_private_gateway
from native_reasoning.eval.parser import split_think_answer
from native_reasoning.eval.textnorm import collapse_ws


class Translator(Protocol):
    name: str

    def translate(self, text: str, *, kind: str = "question") -> str: ...


class IdentityTranslator:
    name = "identity"

    def translate(self, text: str, *, kind: str = "question") -> str:
        return text


class MapTranslator:
    name = "map"

    def __init__(self, mapping: Mapping[str, str]) -> None:
        self.mapping = dict(mapping)

    def translate(self, text: str, *, kind: str = "question") -> str:
        if text in self.mapping:
            return self.mapping[text]
        stripped = text.strip()
        if stripped in self.mapping:
            return self.mapping[stripped]
        raise KeyError(f"no translation for {kind}: {text[:80]!r}")


def prompt_for_kind(kind: str, text: str) -> str:
    if kind == "think":
        return THINK_TRANSLATE_PROMPT.format(text=text)
    if kind == "prompt":
        return PROMPT_TRANSLATE_PROMPT.format(text=text)
    return QUESTION_TRANSLATE_PROMPT.format(text=text)


# A model sometimes wraps a prose translation in a bare or markdown fence.
# A fence with a code language is the answer itself and must stay.
_PROSE_FENCE_OPEN = re.compile(r"^```(?:markdown|md|text|txt|vi|vietnamese)?[ \t]*$", re.IGNORECASE)


def unwrap_translation(raw: str, *, answer_only: bool = False) -> str:
    blob = (raw or "").strip()
    if not blob:
        return ""
    lines = blob.splitlines()
    if len(lines) >= 2 and _PROSE_FENCE_OPEN.match(lines[0].strip()) and lines[-1].strip() == "```":
        blob = "\n".join(lines[1:-1]).strip()
    split = split_think_answer(blob)
    if split.think_close_present:
        body = split.answer_span.strip()
        if not body and not answer_only:
            body = split.thinking.strip()
        return collapse_ws(body) if body and "\n" not in body else body
    if blob.startswith("<think>"):
        return "" if answer_only else split.thinking.strip()
    if len(blob) >= 2 and blob[0] == blob[-1] and blob[0] in {'"', "'"}:
        return blob[1:-1].strip()
    return blob.strip()


class EndpointTranslator:
    name = "endpoint"

    def __init__(
        self,
        client,
        *,
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.extra = extra

    def _model_id(self) -> str:
        return (self.model or getattr(self.client, "model_name", "") or "").lower()

    def _locked_top_p(self) -> float | None:
        model = self._model_id()
        if "kimi-k3.1" in model or "kimi-k3_1" in model:
            return 0.95
        return None

    def _extra(self) -> dict[str, Any] | None:
        extra = dict(self.extra) if self.extra is not None else {}
        model = self._model_id()
        endpoint = getattr(self.client, "endpoint", None)
        kimi_or_glm = "glm-5.3" in model or "glm-5-3" in model or "kimi-k3" in model
        if endpoint is not None and is_private_gateway(endpoint):
            # AGA turns reasoning on for any reasoning_effort, including "low".
            # Translation stays in the answer channel.
            if kimi_or_glm:
                extra["chat_template_kwargs"] = {"thinking": False}
            return extra or None
        if kimi_or_glm:
            extra.setdefault("reasoning_effort", "low")
        if endpoint is None or not is_multi_model_host(endpoint):
            extra.setdefault("chat_template_kwargs", {"enable_thinking": False})
        return extra or None

    def translate(self, text: str, *, kind: str = "question", prompt: str | None = None) -> str:
        sampling = TRANSLATE_THINK_SAMPLING if kind == "think" else TRANSLATE_SAMPLING
        user = prompt if prompt is not None else prompt_for_kind(kind, text)
        top_p = float(self.top_p if self.top_p is not None else sampling["top_p"])
        locked = self._locked_top_p()
        if locked is not None:
            top_p = locked
        call: dict[str, Any] = {
            "temperature": float(self.temperature if self.temperature is not None else sampling["temperature"]),
            "top_p": top_p,
            "max_tokens": int(self.max_tokens if self.max_tokens is not None else sampling["max_tokens"]),
            "extra": self._extra(),
        }
        endpoint = getattr(self.client, "endpoint", None)
        if endpoint is not None and is_private_gateway(endpoint):
            call["headers"] = {"X-Session-ID": f"l2-mt-{abs(hash(text)) % 10**12}"}
        completion = self.client.complete([{"role": "user", "content": user}], **call)
        if getattr(completion, "finish_reason", None) == "length":
            raise ValueError("translation hit the token limit")
        translated = unwrap_translation(completion.text, answer_only=True)
        if not translated.strip():
            # Kimi on a multi-model host often puts the translation in
            # reasoning_content and leaves the answer span empty.
            translated = unwrap_translation(completion.text, answer_only=False)
        return translated
