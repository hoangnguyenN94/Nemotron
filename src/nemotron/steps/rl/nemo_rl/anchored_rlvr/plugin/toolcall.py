# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Next-action tool-use rows (NeMo Gym's "Pivot" RL sets): the conversation so far is the prompt, the expert's next
action is the reference, and a reply is correct when its own next action matches it.

A row's reference is ``TOOLCALL_PREFIX`` + JSON of the expected action, NeMo Gym's shape: ``{"type": "function_call",
"name", "arguments"}`` (a list of them for parallel calls) or ``{"type": "message", "content"}``. The model's reply is
read in the qwen3_coder tool-call format its chat template asks for::

    <tool_call>
    <function=name>
    <parameter=key>
    value
    </parameter>
    </function>
    </tool_call>

Correct: a function-call reference is matched by the same calls: same tool names and argument keys, and values compared
as NeMo Gym's own grader for these sets does (single_step_tool_use_with_argument_comparison; an exact match would
score correct paraphrases 0): numbers within 1e-6, single-word strings (ids, codes, names) case-insensitively equal,
multi-word strings by word similarity >= WORD_SIMILARITY, keys with null values dropped; a message reference
by a non-empty reply with no tool call (the expert's text is not compared: any reply that talks rather than acts is the
right kind of step). The expert's outputs are never training targets: only this check reads them.

Vendored from the reference implementation (behaviour unchanged).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

TOOLCALL_PREFIX = "toolcall:"

_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def expected_of(reference: str | None) -> list[dict[str, Any]] | None:
    """The expected action(s) of a tool-use reference, or None for any other reference."""
    if not reference or not str(reference).startswith(TOOLCALL_PREFIX):
        return None
    ea = json.loads(str(reference)[len(TOOLCALL_PREFIX) :])
    return ea if isinstance(ea, list) else [ea]


def parse_calls(text: str) -> list[dict[str, Any]]:
    """Tool calls in a reply, ``[{"name", "arguments": {...}}]`` (values JSON-parsed where they parse): the qwen3_coder
    format (Nemotron, Qwen), else Gemma 4's ``<|tool_call>call:name{key:value,...}<tool_call|>``."""
    calls = []
    for name, body in _CALL.findall(text or ""):
        args = {}
        for key, raw in _PARAM.findall(body):
            try:
                args[key] = json.loads(raw)
            except ValueError:
                args[key] = raw
        calls.append({"name": name.strip(), "arguments": args})
    return calls or _gemma_calls(text or "")


_GEMMA_CALL = re.compile(r"<\|tool_call>call:([^{\s]+)\{")
_Q = '<|"|>'  # Gemma 4's string delimiter


def _gemma_calls(text: str) -> list[dict[str, Any]]:
    out = []
    for m in _GEMMA_CALL.finditer(text):
        try:
            args, end = _gemma_value(text, m.end() - 1)
        except Exception:  # noqa: BLE001 - a malformed call is no call (graded wrong), never an error
            continue
        if text.startswith("<tool_call|>", end) and isinstance(args, dict):
            out.append({"name": m.group(1), "arguments": args})
    return out


def _gemma_value(s: str, i: int) -> tuple[Any, int]:
    """One value of Gemma 4's call syntax at ``s[i]``: <|"|>string<|"|>, {key:value,...} (keys bare or quoted),
    [value,...], or a bare scalar (number, true, false, null). Returns (value, index after it)."""
    if s.startswith(_Q, i):
        j = s.index(_Q, i + len(_Q))
        return s[i + len(_Q) : j], j + len(_Q)
    if s[i] == "{":
        obj, i = {}, i + 1
        while s[i] != "}":
            if s.startswith(_Q, i):
                key, i = _gemma_value(s, i)
            else:
                j = s.index(":", i)
                key, i = s[i:j], j
            if s[i] != ":":
                raise ValueError("expected ':'")
            obj[key], i = _gemma_value(s, i + 1)
            if s[i] == ",":
                i += 1
        return obj, i + 1
    if s[i] == "[":
        arr, i = [], i + 1
        while s[i] != "]":
            v, i = _gemma_value(s, i)
            arr.append(v)
            if s[i] == ",":
                i += 1
        return arr, i + 1
    m = re.compile(r"[^,}\]]+").match(s, i)
    if m is None:
        raise ValueError(f"no value at {i}")
    raw = m.group(0)
    try:
        return json.loads(raw), m.end()
    except ValueError:
        return raw, m.end()


def _norm(v: Any) -> Any:
    if isinstance(v, str):
        s = " ".join(v.split()).lower()
        try:  # "42" from the XML format against 42 in the reference
            parsed = json.loads(s)
            return _norm(parsed) if not isinstance(parsed, str) else s
        except ValueError:
            return s
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items() if x is not None}
    return v


def _args(a: Any) -> dict[str, Any]:
    if isinstance(a, str):
        try:
            a = json.loads(a) if a.strip() else {}
        except ValueError:
            return {"__raw__": a}
    return _norm(a or {})


def call_key(name: Any, arguments: Any) -> str:
    """v14: a canonical key of one call (name + normalised arguments), to spot a call repeated from earlier turns."""
    return json.dumps([str(name or "").strip(), _args(arguments)], sort_keys=True, default=str)


def prior_call_keys(messages: list[dict[str, Any]]) -> list[str]:
    """v14: keys of the assistant tool calls already in a row's conversation (chat ``tool_calls`` shape)."""
    out = []
    for m in messages or []:
        for c in m.get("tool_calls") or []:
            f = c.get("function") or c
            out.append(call_key(f.get("name"), f.get("arguments")))
    return out


def duplicate_call(reference: str | None, text: str, prior: list[str] | None) -> bool:
    """v14: the reply calls a tool exactly as an earlier turn already did (same name and arguments), and that call is
    not the expected next action. Such repeats are how a model loops on a task it cannot finish."""
    if not prior:
        return False
    try:
        keys = {call_key(c["name"], c.get("arguments")) for c in parse_calls(text)}
        exp = {call_key(e.get("name"), e.get("arguments")) for e in (expected_of(reference) or [])
               if e.get("type") != "message"}  # fmt: skip
    except Exception:  # a reply that cannot be read is never an error
        return False
    return bool((keys & set(prior)) - exp)


def matches(reference: str, text: str) -> bool:
    """Whether the reply's next action is the reference's (see the module docstring). A reply that cannot be read is
    wrong, never an error (a malformed sample must not stop a harvest or a training step)."""
    try:
        return _matches(reference, text)
    except Exception:  # noqa: BLE001
        return False


def _matches(reference: str, text: str) -> bool:
    expected = expected_of(reference)
    calls = parse_calls(text)
    if expected[0].get("type") == "message":
        return not calls and not re.search(r"<\|?tool_call>", text or "") and bool((text or "").strip())
    if len(calls) != len(expected):
        return False
    # each expected call matched by a distinct actual call (order-free, for parallel calls)
    left = list(calls)
    for e in expected:
        hit = next((c for c in left if c["name"] == e["name"] and _same(_loads_args(e.get("arguments")), c["arguments"])),
                   None)  # fmt: skip
        if hit is None:
            return False
        left.remove(hit)
    return True


# Opt-in, training only (``agent_signals``): finer signals for next-action rows than match / no match, so
# the length reward cannot be earned by a short step that only looks right. A message step must state the expert's facts,
# a function step earns partial credit per argument, and steps that change state are told apart from look-ups.
_READ_VERBS = ("get", "find", "search", "list", "lookup", "look_up", "check", "calculate", "think", "read", "query", "fetch",
               "retrieve", "view", "show", "count", "verify", "validate")  # fmt: skip
_FACT = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\b(?=[a-z0-9]*\d)(?=[a-z0-9]*[a-z])[a-z0-9]{4,}\b|\$?\d[\d,]*(?:\.\d+)?", re.I)


def is_write(reference: str | None) -> bool:
    """Whether a function-call reference changes state: any call whose name does not start with a read verb (book,
    cancel, update, transfer, ...). Message references and look-ups are not writes."""
    expected = expected_of(reference) or []
    return any(e.get("type") != "message" and not str(e.get("name", "")).lower().startswith(_READ_VERBS) for e in expected)


def _facts(text: str) -> set[str]:
    """Emails, ids / codes (letters and digits) and numbers in a text, lower-cased, numbers without $ and commas."""
    out = set()
    for m in _FACT.finditer(text or ""):
        f = m.group(0).lower().lstrip("$").replace(",", "").rstrip(".")  # "...mia@x.com." ends a sentence
        try:
            f = f"{float(f):g}"
        except ValueError:
            pass
        out.add(f)
    return out


def message_coverage(reference: str | None, text: str) -> float | None:
    """For a message reference, the share of its facts (``_facts``) the reply states; None for other references and for
    messages that state none (nothing checkable: a greeting, a question without ids)."""
    expected = expected_of(reference)
    if not expected or expected[0].get("type") != "message":
        return None
    facts = _facts(_text(expected[0].get("content")))
    if not facts:
        return None
    got = _facts(text)
    return sum(f in got for f in facts) / len(facts)


# Opt-in, training only (``agent_signals.grounded``): an identifier the agent states must come from the conversation,
# not be invented (e.g. a confirmation code no tool returned). The next-action grade cannot see that, as a reference
# message rarely holds an id to compare with. Shapes only, no
# word lists: an id is an email or a token mixing 2+ letters and 2+ digits, grounded when the conversation or the
# reference contains it; a number with a 1-3 letter suffix (10am, 21st, 128gb) is a quantity, not an id.
_ID = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\b(?=(?:[a-z0-9_-]*\d){2})(?=(?:[a-z0-9_-]*[a-z]){2})[a-z0-9]+(?:[-_][a-z0-9]+)*\b",
                 re.I)  # fmt: skip
_QUANTITY = re.compile(r"\d+[a-z]{1,3}")


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9@]", "", s.lower())


def ungrounded_ids(context: str, reference: str | None, text: str) -> list[str]:
    """The identifiers a reply states (emails; codes of 5+ characters with 2+ letters and 2+ digits) that appear neither
    in ``context`` (the conversation so far: user turns, tool outputs, earlier replies) nor in the reference, compared
    without case or separators. A number with a 1-3 letter suffix is a quantity (``10am``, ``21st``, ``128gb``)."""
    seen = _squash(context) + "|" + _squash(str(reference or ""))
    out = []
    for m in _ID.finditer(text or ""):
        tok, sq = m.group(0), _squash(m.group(0))
        if len(sq) >= 5 and not _QUANTITY.fullmatch(sq) and sq not in seen:
            out.append(tok)
    return out


def partial_credit(reference: str, text: str) -> float:
    """A graded next action in [0, 1]: 1 when ``matches``; else each expected call takes the best unused actual call of
    the same name, scoring 0.5 + 0.5 x its share of matching arguments (0 without one), summed over max(expected,
    actual) calls so extra calls cost too. Message references score as ``matches``."""
    try:
        if matches(reference, text):
            return 1.0
        expected = expected_of(reference)
        if expected[0].get("type") == "message":
            return 0.0
        left, total = list(parse_calls(text)), 0.0
        for e in expected:
            want = {k: v for k, v in _loads_args(e.get("arguments")).items() if v is not None}
            best, pick = 0.0, None
            for c in left:
                if c["name"] != e["name"]:
                    continue
                got = c["arguments"]
                s = 0.5 + 0.5 * (sum(k in got and _same(v, got[k]) for k, v in want.items()) / len(want) if want else 1.0)
                if s > best:
                    best, pick = s, c
            if pick is not None:
                left.remove(pick)
            total += best
        return total / max(len(expected), len(expected) + len(left))
    except Exception:  # noqa: BLE001
        return 0.0


WORD_SIMILARITY = 0.1
"""NeMo Gym's single_step_tool_use_with_argument_comparison rule for string arguments: shared words (multiset) over the
words of both strings at least this (the value its config uses). Free-text fields (a transfer reason, a note) pass when
they are about the same thing; ids, names and codes differ in their only word and fail."""


def _loads_args(a: Any) -> dict[str, Any]:
    if isinstance(a, str):
        try:
            return json.loads(a) if a.strip() else {}
        except ValueError:
            return {}
    return a or {}


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.\-_@:/][a-z0-9]+)*", s.lower())


def _same(expected: Any, actual: Any) -> bool:
    """NeMo Gym's argument comparison: same keys for objects, element-wise lists, numbers within 1e-6 (a number written
    as a string counts), strings by word similarity, everything else equal. Values the model wrote as JSON strings
    ("42", "true") are compared as what they parse to."""
    if isinstance(actual, str) and not isinstance(expected, str):
        try:
            actual = json.loads(actual)
        except ValueError:
            return False
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(k for k, v in expected.items() if v is not None) != set(
                k for k, v in actual.items() if v is not None):  # fmt: skip
            return False
        return all(_same(v, actual[k]) for k, v in expected.items() if v is not None)
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(map(_same, expected, actual))
    if isinstance(expected, bool) or expected is None:
        return expected == actual
    if isinstance(expected, (int, float)):
        try:
            return abs(float(actual) - float(expected)) < 1e-6
        except (TypeError, ValueError):
            return False
    if isinstance(expected, str):
        a = actual if isinstance(actual, str) else json.dumps(actual)
        if a.strip().lower() == expected.strip().lower():
            return True
        ew, aw = Counter(_words(expected)), Counter(_words(a))
        total = sum(ew.values()) + sum(aw.values())
        return total > 0 and sum((ew & aw).values()) / total >= WORD_SIMILARITY and sum(ew.values()) > 1
    return expected == actual


# ---------------- NeMo Gym (Responses API) records -> chat messages ----------------


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict))
    return content or ""


def chat_messages(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A Responses-API input list as chat messages: assistant tool calls (``arguments`` a JSON string, as the OpenAI
    API takes them), tool results, user and system turns. The source models' reasoning items are dropped: the model
    never sees another model's thinking."""
    out: list[dict[str, Any]] = []
    for it in items:
        kind, role = it.get("type"), it.get("role")
        if kind == "reasoning":
            continue
        if kind == "function_call":
            call = {"id": it.get("call_id") or it.get("id"), "type": "function",
                    "function": {"name": it["name"], "arguments": it.get("arguments") or "{}"}}  # fmt: skip
            if out and out[-1]["role"] == "assistant" and out[-1].get("tool_calls") and not out[-1]["content"]:
                out[-1]["tool_calls"].append(call)  # parallel calls: one assistant turn
            else:
                out.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif kind == "function_call_output":
            out.append({"role": "tool", "tool_call_id": it.get("call_id"), "content": _text(it.get("output")).strip()})
        elif role in ("system", "user", "assistant", "developer"):
            out.append({"role": "system" if role == "developer" else role, "content": _text(it.get("content")).strip()})
    return out


def chat_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Responses-API tool definitions in the chat-completions shape."""
    return [t if "function" in t else {"type": "function", "function": {k: t[k] for k in ("name", "description",
            "parameters") if k in t}} for t in tools or []]  # fmt: skip


def template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages for a local chat-template render: tool-call arguments as mappings (the template iterates them)."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=_loads(c["function"].get(
                "arguments")))) for c in m["tool_calls"]])  # fmt: skip
        out.append(m)
    return out


def _loads(a: Any) -> dict[str, Any]:
    if isinstance(a, str):
        try:
            return json.loads(a) if a.strip() else {}
        except ValueError:
            return {}
    return a or {}


def render_kwargs(row: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(messages, extra apply_chat_template kwargs) of a row: unchanged for rows without tools."""
    if not row.get("tools"):
        return row["messages"], {}
    return template_messages(row["messages"]), {"tools": row["tools"]}
