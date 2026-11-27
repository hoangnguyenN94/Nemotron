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

"""NeMo-RL data processor of the anchored RLVR recipe: self-harvest rows -> rollout prompts.

Each row (``data_prep/self_harvest`` output) carries the user ``messages``, its ``label``, ``domain``, ``L_off``
(``1 +`` the mean length of its finished non-thinking samples), ``g`` (their solve rate) and ``trace`` (its shortest
correct thinking trace). The prompt is rendered as in the reference implementation:

- Stage 1 (thinking OFF): the chat template with ``enable_thinking=False``.
- Stage 2 (thinking ON): the chat template with ``enable_thinking=True``, then the family's ``teacher_open``.

Stage 1 also stores the teacher prefix: the thinking-ON prompt, the row's trace, then the think close, each tokenised
on its own. The estimator appends the student's tokens to it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

PROCESSOR_NAME = "anchored_rlvr"


@dataclass(frozen=True)
class Layout:
    think_close: str
    """Text of the think close; its first token ends the thinking."""
    teacher_open: str
    """Appended to the thinking-ON render ("" when the template already opens the thinking)."""
    eot: str
    """End-of-turn token."""
    tool_tokens: tuple[str, ...] = ()
    """Tokens of the family's tool-call syntax that the tokenizer marks special. NeMo-RL hands environments
    ``decode(..., skip_special_tokens=True)``; these must stay visible or the scorer cannot parse a tool call."""


# Per-family prompt layout (the fields this recipe uses).
LAYOUTS = {
    # Qwen3 / Qwen3-MoE (the tiny test model): the ON generation prompt ends "assistant\n".
    "qwen3": Layout("</think>\n\n", "<think>\n", "<|im_end|>"),
    # Qwen3.5 / Qwen3.6: the ON generation prompt already opens "<think>\n".
    "qwen3_5": Layout("</think>\n\n", "", "<|im_end|>"),
    # Nemotron-H (3.5 Lightning): ON ends "<think>\n".
    "nemotron_h": Layout("</think>", "", "<|im_end|>"),
    # Gemma 4: the ON generation prompt ends "<|turn>model\n"; the model opens the thought channel.
    "gemma4": Layout("<channel|>", "<|channel>thought\n", "<turn|>", ("<|tool_call>", "<tool_call|>", '<|"|>')),
}


def ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def prompt_ids(
    tokenizer: Any, messages: list[dict[str, Any]], *, thinking: bool, family: str, tools: list | None = None
) -> list[int]:
    """The rollout prompt: the OFF render, or the ON render plus ``teacher_open`` (``tools`` for tool-use rows)."""
    extra = {"tools": tools} if tools else {}
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking, **extra
    )
    return ids(tokenizer, text + (LAYOUTS[family].teacher_open if thinking else ""))


def teacher_prefix_ids(
    tokenizer: Any, messages: list[dict[str, Any]], trace: str, *, family: str, tools: list | None = None
) -> list[int]:
    """The teacher's context before the student's tokens: ON prompt + trace + think close (separately tokenised)."""
    return (
        prompt_ids(tokenizer, messages, thinking=True, family=family, tools=tools)
        + ids(tokenizer, trace)
        + ids(tokenizer, LAYOUTS[family].think_close)
    )


def special_ids(tokenizer: Any, family: str) -> tuple[int, int]:
    """(think-close token id, end-of-turn token id) of a family."""
    lay = LAYOUTS[family]
    return ids(tokenizer, lay.think_close)[0], tokenizer.convert_tokens_to_ids(lay.eot)


def show_tokens(tokenizer: Any, family: str) -> None:
    """Keep the family's think close, end of turn and tool-call tokens in ``decode(..., skip_special_tokens=True)``,
    the text NeMo-RL gives environments, so the environment sees where a turn stopped and can parse tool calls (Gemma 4
    marks all of them special; Nemotron and Qwen the end of turn). Only their ``special`` flag changes: encoding is
    untouched. Then checks that a tool call rendered by the chat template survives that decode (check_tool_calls)."""
    import json

    from tokenizers import Tokenizer

    lay = LAYOUTS[family]
    wanted = {ids(tokenizer, lay.think_close)[0], tokenizer.convert_tokens_to_ids(lay.eot)}
    wanted |= {tokenizer.convert_tokens_to_ids(t) for t in lay.tool_tokens}
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    hidden = [t for t in spec["added_tokens"] if t["id"] in wanted and t.get("special")]
    if hidden:
        for t in hidden:
            t["special"] = False
        tokenizer._tokenizer = Tokenizer.from_str(json.dumps(spec))
    for i in wanted:
        if not tokenizer.decode([i], skip_special_tokens=True):
            raise RuntimeError(f"token {i} still hidden by skip_special_tokens")
    check_tool_calls(tokenizer)


PROBE_TOOL = {"type": "function", "function": {"name": "get_order", "description": "Look up an order.", "parameters": {
    "type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}  # fmt: skip


def check_tool_calls(tokenizer: Any) -> None:
    """A tool call rendered by the model's own chat template, encoded and decoded the way NeMo-RL hands text to
    environments, must parse back to the same call; otherwise every tool-call reply would score 0. Templates that
    cannot render tool calls are skipped."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import parse_calls

    msgs = [{"role": "user", "content": "Where is order A1?"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                "name": "get_order", "arguments": {"order_id": "A1"}}}]}]  # fmt: skip
    try:
        text = tokenizer.apply_chat_template(msgs, tools=[PROBE_TOOL], tokenize=False)
    except Exception:  # noqa: BLE001 - no tool-call support in this template
        return
    if "get_order" not in text:
        return
    seen = tokenizer.decode(tokenizer(text, add_special_tokens=False)["input_ids"], skip_special_tokens=True)
    calls = [c for c in parse_calls(seen) if c["name"] == "get_order"]
    if not calls or str(calls[0]["arguments"].get("order_id")) != "A1":
        raise RuntimeError(
            "a tool call rendered by the chat template does not parse after decode(skip_special_tokens=True): add "
            f"the family's tool-call tokens to Layout.tool_tokens. Decoded text: {seen[-300:]!r}"
        )


def chat_of(datum: dict[str, Any]) -> tuple[list[dict[str, Any]], list | None]:
    """(messages, tools) of a row. Tool-use rows carry the full conversation (assistant tool calls, tool results)
    and the tool list as ``chat_json`` (one JSON string, so the dataset's columns keep one schema); they render
    through ``toolcall.render_kwargs`` (tool-call arguments as mappings, ``tools=`` to the template).
    Other rows use their ``messages`` (role, content)."""
    if datum.get("chat_json"):
        import json

        from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import render_kwargs

        chat = json.loads(datum["chat_json"])
        messages, extra = render_kwargs({"messages": chat["messages"], "tools": chat.get("tools")})
        return messages, extra.get("tools")
    return [{"role": m["role"], "content": m["content"]} for m in datum["messages"]], None


def env_info(datum: dict[str, Any], *, stage: int) -> dict[str, Any]:
    """The per-row metadata the environment and the estimators read (``extra_env_info``)."""
    return {
        "id": datum["id"],
        "label": datum["label"],
        "domain": datum.get("domain", ""),
        "L_off": float(datum["L_off"]),
        "g": float(datum["g"]),
        "stage": stage,
    }


def anchored_processor(
    datum_dict: dict[str, Any],
    task_data_spec: Any,
    tokenizer: Any,
    max_seq_length: int,
    idx: int,
    *,
    stage: int,
    family: str,
    think_cap: dict[str, Any] | None = None,
    v11: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """NeMo-RL ``TaskDataProcessFnCallable``: one row -> ``DatumSpec`` (bind ``stage`` / ``family`` with partial).

    ``think_cap`` (opt-in ``anchored.think_cap_msg``, ``{cap, frac}``): Stage-2 message rows get the first-turn
    think-cap sentinel (``reply_cap.think_cap_marker``) as their stop strings."""
    import torch

    messages, tools = chat_of(datum_dict)
    pre_tool = v11_pre_tool(datum_dict, (v11 or {}).get("pre_tool")) if stage == 2 else None
    if pre_tool:
        messages = with_system_note(messages, pre_tool)
    thinking = stage == 2
    prompt = prompt_ids(tokenizer, messages, thinking=thinking, family=family, tools=tools)
    info = env_info(datum_dict, stage=stage)
    if stage == 2 and v11 and v11.get("budget") and datum_dict.get("trace"):
        info["trace_tokens"] = len(ids(tokenizer, str(datum_dict["trace"])))  # v13: the row's shortest correct thinking
    if stage == 2 and v11 and v11.get("dup_call") and is_agent_label(datum_dict.get("label")):
        from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import prior_call_keys

        info["prior_calls"] = prior_call_keys(messages)  # v14: calls already made earlier in the conversation
    if stage == 2 and v11 and v11.get("pre_tool") and is_agent_label(datum_dict.get("label")):
        info["pre_tool"] = bool(pre_tool)  # v11: the speak-before-tools instruction is in this row's system prompt
        if (v11.get("pre_tool") or {}).get("natural"):  # v15: first call of a turn + the agent's earlier spoken lines
            convo = [m for m in messages if m.get("role") != "system"]
            info["first_call"] = bool(convo) and convo[-1].get("role") == "user"
            info["earlier_lines"] = [str(m.get("content") or "").strip() for m in convo
                                     if m.get("role") == "assistant" and str(m.get("content") or "").strip()][-6:]
    if stage == 1 and datum_dict.get("trace"):
        info["teacher_prefix_ids"] = teacher_prefix_ids(
            tokenizer, messages, datum_dict["trace"], family=family, tools=tools
        )
    token_ids = torch.tensor(prompt, dtype=torch.long)
    loss_multiplier = 1.0
    if len(prompt) >= max_seq_length:  # as NeMo-RL's math processor: keep a stub, out of the loss
        token_ids = token_ids[: min(4, max_seq_length)]
        loss_multiplier = 0.0
    out = {
        "message_log": [{"role": "user", "content": tokenizer.decode(prompt), "token_ids": token_ids}],
        "length": len(prompt),
        "extra_env_info": info,
        "loss_multiplier": loss_multiplier,
        "idx": idx,
        "task_name": datum_dict["task_name"],
    }
    stops = first_turn_stop_strings(datum_dict.get("label"), stage=stage, think_cap=think_cap)
    nothink = v11_nothink_marker(datum_dict.get("label"), (v11 or {}).get("nothink"), tokenizer, family) if stage == 2 else None
    if nothink:
        stops = (stops or []) + [nothink]
    if stops:
        out["stop_strings"] = stops
    return out


def first_turn_stop_strings(label: Any, *, stage: int, think_cap: dict[str, Any] | None) -> list[str] | None:
    """The think-cap sentinel for a Stage-2 message row when ``think_cap`` is set, else None (stock behaviour)."""
    if stage != 2 or not think_cap:
        return None
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.kl_split import is_message_label
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap import think_cap_marker

    if not is_message_label(label):
        return None
    return [think_cap_marker(int(think_cap["cap"]), float(think_cap["frac"]))]


def is_agent_label(label: Any) -> bool:
    return str(label or "").startswith("toolcall:")


def v11_nothink_marker(label: Any, cfg: dict[str, Any] | None, tokenizer: Any, family: str) -> str | None:
    """v11 adaptive no-think: the first-turn sentinel with this row kind's forced share (``agent`` for next-action
    rows, ``reason`` for the rest; code rows none: their reply cap would cut programs), or None."""
    if not cfg:
        return None
    if str(label or "").startswith("code:"):
        return None
    agent = is_agent_label(label)
    p = float(cfg.get("agent" if agent else "reason", 0.0))
    p_think = float(cfg.get("think_agent" if agent else "think_reason", 0.0))  # v11f forced-think share
    if p <= 0 and p_think <= 0:
        return None
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap import nothink_marker

    return nothink_marker(p, special_ids(tokenizer, family)[0], int(cfg.get("cap", 1024)), p_think,
                          int(cfg.get("min_think", 8)))  # fmt: skip


def v11_pre_tool(datum: dict[str, Any], cfg: dict[str, Any] | None) -> str | None:
    """v11 speak-before-tools: the instruction text for a deterministic ``share`` of agent rows (by row id), else None.
    Rows without it keep the plain prompt, where the reward asks for no text before a tool call (τ²-style APIs reject a
    message that has both), so the behaviour follows the instruction instead of leaking into every agent."""
    if not cfg or not is_agent_label(datum.get("label")):
        return None
    import hashlib

    h = int(hashlib.md5(str(datum.get("id")).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return str(cfg["text"]) if h < float(cfg.get("share", 0.5)) else None


def with_system_note(messages: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    """``messages`` with ``note`` appended to the system message (one is added when there is none)."""
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
        msgs[0]["content"] = msgs[0]["content"].rstrip() + "\n\n" + note
    else:
        msgs.insert(0, {"role": "system", "content": note})
    return msgs


def register(*, stage: int, family: str, name: str = PROCESSOR_NAME, think_cap: dict[str, Any] | None = None,
             v11: dict[str, Any] | None = None) -> None:
    """Register the processor with NeMo-RL for this stage and model family."""
    from nemo_rl.data.processors import PROCESSOR_REGISTRY, register_processor

    if family not in LAYOUTS:
        raise ValueError(f"unknown family {family!r}; have {sorted(LAYOUTS)}")
    if name in PROCESSOR_REGISTRY:
        return
    register_processor(name, partial(anchored_processor, stage=stage, family=family, think_cap=think_cap, v11=v11))
