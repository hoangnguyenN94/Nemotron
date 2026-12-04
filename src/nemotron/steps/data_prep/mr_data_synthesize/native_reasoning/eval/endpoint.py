from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal, Sequence
from urllib.parse import urlparse, urlunparse

EndpointKind = Literal["chat", "completions"]


@dataclass(frozen=True)
class Endpoint:
    original: str
    base_url: str
    chat_url: str
    completions_url: str
    models_url: str
    kind: EndpointKind


@dataclass(frozen=True)
class Completion:
    text: str
    n_tokens: int | None
    finish_reason: str | None
    model: str | None
    raw: dict[str, Any]


class EndpointError(RuntimeError):
    pass


_PAYLOAD_LOCK = frozenset({"model", "messages", "prompt", "temperature", "top_p", "max_tokens", "stream"})
_CONNECTION_MARKERS = (
    "connection refused",
    "nodename nor servname",
    "name or service not known",
    "timed out",
    "timeout",
    "network is unreachable",
    "connection reset",
    "failed to resolve",
    "errno 61",
    "errno 111",
)


def resolve_api_key(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    for name in ("NVIDIA_API_KEY", "NGC_API_KEY", "OPENAI_API_KEY", "API_KEY"):
        value = os.environ.get(name)
        if value:
            return value
    return None


def normalize_model_url(model_url: str) -> Endpoint:
    raw = (model_url or "").strip()
    if not raw:
        raise ValueError("model-url is empty")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("model-url must be an HTTP(S) OpenAI-compatible endpoint")

    path = parsed.path.rstrip("/")
    lower = path.lower()
    kind: EndpointKind = "chat"
    if lower.endswith("/chat/completions"):
        root_path = path[: -len("/chat/completions")]
    elif lower.endswith("/completions"):
        root_path = path[: -len("/completions")]
        kind = "completions"
    else:
        root_path = path
        if not root_path.endswith("/v1"):
            root_path = f"{root_path}/v1" if root_path else "/v1"

    def _join(suffix: str) -> str:
        return urlunparse(
            (parsed.scheme, parsed.netloc, f"{root_path}{suffix}", "", "", "")
        )

    base = urlunparse((parsed.scheme, parsed.netloc, root_path, "", "", ""))
    return Endpoint(
        original=raw,
        base_url=base,
        chat_url=_join("/chat/completions"),
        completions_url=_join("/completions"),
        models_url=_join("/models"),
        kind=kind,
    )


def build_payload(
    *,
    model: str,
    messages: Sequence[dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    kind: EndpointKind = "chat",
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if kind == "chat":
        payload["messages"] = list(messages)
    else:
        payload["prompt"] = messages_to_prompt(messages)
    if extra_body:
        for key, value in extra_body.items():
            if key in _PAYLOAD_LOCK:
                continue
            payload[key] = value
    return payload


def is_multi_model_host(endpoint: Endpoint) -> bool:
    host = urlparse(endpoint.base_url).netloc.lower()
    return "nvidia.com" in host or "openai.com" in host


def is_private_gateway(endpoint: Endpoint | None) -> bool:
    """True for an internal gateway on a private IP, such as AGA."""
    if endpoint is None:
        return False
    host = (urlparse(endpoint.base_url).hostname or "").lower()
    if host in {"", "localhost", "127.0.0.1", "::1"}:
        return False
    parts = host.split(".")
    if len(parts) != 4 or not all(part.isdigit() for part in parts):
        return False
    first, second = int(parts[0]), int(parts[1])
    if first == 10 or (first == 192 and second == 168):
        return True
    return first == 172 and 16 <= second <= 31


def is_timeout_error(exc: BaseException) -> bool:
    """True when a request failed because the socket/deadline timed out."""
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, BaseException) and is_timeout_error(reason):
        return True
    text = str(exc).lower()
    return "timed out" in text or "timeout" in text


def retry_delay_s(code: int, attempt: int, headers: Any | None = None) -> float:
    """Backoff for retryable HTTP errors. 429 waits longer and honors Retry-After."""
    if int(code) == 429:
        delay = 20.0 * (attempt + 1)
        raw = None
        if headers is not None:
            raw = headers.get("Retry-After")
        if raw:
            try:
                delay = max(delay, float(raw))
            except (TypeError, ValueError):
                pass
        return min(delay, 120.0)
    return float(min(2 ** attempt, 8))


def is_connection_error(exc: BaseException) -> bool:
    blob = str(exc).lower()
    return any(marker in blob for marker in _CONNECTION_MARKERS)


def messages_to_prompt(messages: Sequence[dict[str, str]]) -> str:
    if len(messages) > 1 and messages[-1].get("role") == "assistant":
        head = "\n\n".join(msg.get("content", "") for msg in messages[:-1])
        return head + str(messages[-1].get("content") or "")
    return "\n\n".join(msg.get("content", "") for msg in messages)


def parse_completion(body: dict[str, Any]) -> Completion:
    choices = body.get("choices") or []
    if not choices:
        raise EndpointError(f"endpoint returned no choices: {body!r}"[:500])
    choice = choices[0]
    text = ""
    message = choice.get("message") or {}
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if reasoning and "</think>" not in text:
            if not text and choice.get("finish_reason") == "length":
                text = f"<think>{reasoning}"
            else:
                text = f"<think>{reasoning}</think>\n{text}"
    if not text:
        text = str(choice.get("text") or "")
    usage = body.get("usage") or {}
    n_tokens = usage.get("completion_tokens")
    if n_tokens is not None:
        try:
            n_tokens = int(n_tokens)
        except (TypeError, ValueError):
            n_tokens = None
    return Completion(
        text=text,
        n_tokens=n_tokens,
        finish_reason=choice.get("finish_reason"),
        model=body.get("model"),
        raw=body,
    )


class OpenAIChatClient:
    def __init__(
        self,
        endpoint: Endpoint,
        model_name: str,
        *,
        api_key: str | None = None,
        timeout: float = 600.0,
        extra_body: dict[str, Any] | None = None,
        retries: int = 6,
    ) -> None:
        self.endpoint = endpoint
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.extra_body = dict(extra_body or {})
        self.retries = retries

    def _headers(self, extra_headers: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "close",
            # Avoid Cloudflare rejecting urllib's default Python-urllib signature.
            "User-Agent": "curl/8.7.1",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra_headers:
            headers.update(extra_headers)
        return headers

    def _urlopen_once(
        self,
        url: str,
        payload: dict[str, Any] | None,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        method = "GET" if payload is None else "POST"
        req = urllib.request.Request(url, data=data, headers=self._headers(extra_headers), method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
        if not raw.strip():
            return {}
        body = json.loads(raw)
        if isinstance(body, dict) and body.get("error"):
            raise EndpointError(str(body["error"]))
        return body if isinstance(body, dict) else {"data": body}

    def _request_json(
        self,
        url: str,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        deadline = float(self.timeout) + 1.0
        for attempt in range(self.retries):
            box: dict[str, Any] = {}

            def run() -> None:
                try:
                    box["ok"] = self._urlopen_once(url, payload, extra_headers)
                except Exception as exc:  # noqa: BLE001
                    box["err"] = exc

            worker = threading.Thread(target=run, name="http-req", daemon=True)
            try:
                worker.start()
                worker.join(timeout=deadline)
                if worker.is_alive():
                    raise EndpointError(f"request to {url} timed out after {deadline:.0f}s")
                if "err" in box:
                    raise box["err"]
                if "ok" in box:
                    return box["ok"]
                raise EndpointError(f"request to {url} returned no result")
            except TimeoutError as exc:
                raise EndpointError(f"request to {url} timed out: {exc}") from exc
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_error = EndpointError(f"HTTP {exc.code} from {url}: {detail[:800]}")
                if exc.code in {408, 409, 429, 500, 502, 503, 504} and attempt + 1 < self.retries:
                    time.sleep(retry_delay_s(exc.code, attempt, exc.headers))
                    continue
                raise last_error from exc
            except EndpointError:
                raise
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                ConnectionError,
                json.JSONDecodeError,
            ) as exc:
                if is_timeout_error(exc):
                    raise EndpointError(f"request to {url} timed out: {exc}") from exc
                last_error = EndpointError(f"request to {url} failed: {exc}")
                if attempt + 1 < self.retries:
                    time.sleep(min(2 ** (attempt + 1), 30))
                    continue
                raise last_error from exc
        raise last_error or EndpointError(f"request to {url} failed")

    def list_models(self) -> list[str]:
        body = self._request_json(self.endpoint.models_url)
        rows = body.get("data") or body.get("models") or []
        ids: list[str] = []
        for row in rows:
            if isinstance(row, dict) and row.get("id"):
                ids.append(str(row["id"]))
            elif isinstance(row, str):
                ids.append(row)
        return ids

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        extra: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Completion:
        url = self.endpoint.chat_url if self.endpoint.kind == "chat" else self.endpoint.completions_url
        extra_body = dict(self.extra_body)
        if extra:
            extra_body.update(extra)
        payload = build_payload(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            kind=self.endpoint.kind,
            extra_body=extra_body,
        )
        body = self._request_json(url, payload, extra_headers=headers)
        return parse_completion(body)


def detect_model_name(endpoint: Endpoint, api_key: str | None, explicit: str | None) -> str:
    if explicit:
        return explicit
    if is_multi_model_host(endpoint):
        raise EndpointError("this host serves many models; pass --model-name explicitly")
    client = OpenAIChatClient(endpoint, model_name="unknown", api_key=api_key, timeout=30.0, retries=1)
    try:
        ids = client.list_models()
    except EndpointError as exc:
        raise EndpointError(
            "could not auto-detect --model-name from /v1/models; pass --model-name explicitly"
        ) from exc
    if not ids:
        raise EndpointError("/v1/models returned no ids; pass --model-name")
    return ids[0]
