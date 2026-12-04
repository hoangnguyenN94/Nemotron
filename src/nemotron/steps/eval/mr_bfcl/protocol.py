# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""BFCL v4 helpers for EvalScope. The scored splits live in bfcl-eval.

Spec: https://huggingface.co/datasets/tuandunghcmut/BFCL_v4_information
``live_relevance`` is requested and reported. Official OVERALL excludes it.
``web_search_*`` need ``SERPAPI_API_KEY``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from nemotron.steps.eval.mr_l2.constants import FORCED_OPENERS, THINK_OPEN

DATASET_URL = "https://huggingface.co/datasets/tuandunghcmut/BFCL_v4_information"
def forced_prefix(language: str) -> str:
    """Opener used when mode is forced and thinking_prefix is unset."""
    try:
        return FORCED_OPENERS[language]
    except KeyError as exc:
        raise ValueError(f"no forced opener for {language!r}") from exc


# Vietnamese opener. Callers that already know the language should use forced_prefix.
VI_FORCED_PREFIX = FORCED_OPENERS["vi"]

NON_LIVE = (
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
)
LIVE = (
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
)
HALLUCINATION = (
    "irrelevance",
    "live_irrelevance",
    "live_relevance",
)
MULTI_TURN = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)
MEMORY = (
    "memory_kv",
    "memory_vector",
    "memory_rec_sum",
)
WEB_SEARCH = (
    "web_search_base",
    "web_search_no_snippet",
)
UNSUPPORTED_CREATE_KEYS = ("store",)


def scoring_subsets(*, include_web_search: bool) -> tuple[str, ...]:
    rows = NON_LIVE + LIVE + HALLUCINATION + MULTI_TURN + MEMORY
    if include_web_search:
        rows = rows + WEB_SEARCH
    return rows


def thinking_extra_body() -> dict[str, Any]:
    return {
        "enable_thinking": True,
        "chat_template_kwargs": {"enable_thinking": True},
    }


def forced_prefill(prefix: str) -> str:
    """Assistant continuation inside the think block (vLLM continue_final_message)."""
    return f"{THINK_OPEN}\n{prefix}\n"


def message_role(message: Any) -> str:
    if isinstance(message, Mapping):
        return str(message.get("role") or "")
    return str(getattr(message, "role", "") or "")


def apply_forced_prefix(
    messages: Sequence[Any],
    extra_body: Mapping[str, Any] | None,
    thinking_prefix: str,
) -> tuple[list[Any], dict[str, Any]]:
    extra = dict(extra_body or {})
    out = list(messages)
    if not out or message_role(out[-1]) == "assistant":
        return out, extra
    out.append({"role": "assistant", "content": forced_prefill(thinking_prefix)})
    extra["continue_final_message"] = True
    extra["add_generation_prompt"] = False
    return out, extra


def patch_chat_create_kwargs(
    kwargs: Mapping[str, Any],
    *,
    extra_body: Mapping[str, Any] | None = None,
    thinking_prefix: str | None = None,
    max_tokens: int | None = None,
    top_p: float | None = None,
) -> dict[str, Any]:
    out = dict(kwargs)
    for key in UNSUPPORTED_CREATE_KEYS:
        out.pop(key, None)
    if max_tokens is not None:
        out.setdefault("max_tokens", max_tokens)
    if top_p is not None:
        out.setdefault("top_p", top_p)
    merged = dict(extra_body or {})
    incoming = out.get("extra_body")
    if isinstance(incoming, Mapping):
        chat = dict(merged.get("chat_template_kwargs") or {})
        chat.update(incoming.get("chat_template_kwargs") or {})
        merged.update(incoming)
        if chat:
            merged["chat_template_kwargs"] = chat
    prefix = (thinking_prefix or "").strip()
    if prefix:
        messages = out.get("messages") or []
        copied = [dict(m) if isinstance(m, Mapping) else m for m in messages]
        copied, merged = apply_forced_prefix(copied, merged, prefix)
        out["messages"] = copied
    if merged:
        out["extra_body"] = merged
    return out


def jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return jsonable(to_dict())
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        return jsonable(dump())
    if hasattr(obj, "__dict__"):
        return jsonable({k: v for k, v in vars(obj).items() if not str(k).startswith("_")})
    return str(obj)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def metrics_have_scores(metrics: Mapping[str, Any]) -> bool:
    """True when EvalScope produced an overall accuracy and at least one subset score."""
    scores = metrics.get("scores")
    overall = metrics.get("overall_acc")
    if isinstance(overall, bool) or not isinstance(overall, (int, float)):
        return False
    return isinstance(scores, Mapping) and bool(scores)


def extract_subset_scores(payload: Any) -> dict[str, dict[str, float]]:
    """Pull per-subset acc / n from nested EvalScope report JSON."""
    scores: dict[str, dict[str, float]] = {}

    def consider(subset: str, score: Any, num: Any = None) -> None:
        name = str(subset or "").strip()
        value = _as_float(score)
        if not name or value is None:
            return
        row = scores.setdefault(name, {})
        row["acc"] = value
        n = _as_float(num)
        if n is not None:
            row["n"] = n

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            subset = node.get("subset") or node.get("name") or node.get("Subset")
            score = node.get("score") or node.get("Score") or node.get("acc")
            num = node.get("num") or node.get("Num") or node.get("n")
            if subset and score is not None:
                consider(str(subset), score, num)
            metrics = node.get("metrics")
            if isinstance(metrics, Mapping) and "acc" in metrics and subset:
                consider(str(subset), metrics.get("acc"), num)
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                walk(value)

    walk(payload)
    return scores
