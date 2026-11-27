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

"""v8 Stage 3: one τ²-bench worker process per task group (one database), driven over JSON lines.

Runs in the τ²-bench venv (Python >= 3.12) with ``TAU2_DATA_DIR`` set to the group's data dir, so τ²'s registry loads
that group's tasks and database. Each episode is a ``tau2.gym.AgentGymEnv`` (τ²'s own orchestrator, simulated user and
evaluator); the trainer plays the agent one action at a time. No imports from this repository.

stdin, one JSON object per line:
  {"op": "reset", "eid": str, "task_id": str, "user_base": str}   start an episode (the user's first turn included)
  {"op": "step", "eid": str, "action": str}                        the agent's action: a tool-call JSON or plain text
  {"op": "close", "eid": str}
stdout, one JSON object per request: {"eid", "ok", "messages", "system", "tools", "done", "reward", "error"}
  messages: the full conversation so far as chat messages (user / assistant with tool_calls / tool), what the served
  agent would be sent; system and tools only on reset.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from loguru import logger

logger.remove()
logger.add(sys.stderr, level=os.environ.get("S3_TAU2_LOG", "WARNING"))

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT  # noqa: E402
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage  # noqa: E402
from tau2.gym.gym_agent import AgentGymEnv  # noqa: E402

DOMAIN = os.environ["S3_DOMAIN"]
MAX_STEPS = int(os.environ.get("S3_MAX_STEPS", "60"))
USER_MODEL = os.environ.get("S3_USER_MODEL", "openai/user-local")
_episodes: dict[str, AgentGymEnv] = {}
_lock = threading.Lock()
_out = threading.Lock()


def _chat(messages) -> list[dict]:
    """τ² messages → OpenAI-style chat messages (what τ²'s LLM agent sends the served model)."""
    out = []
    for m in messages:
        if isinstance(m, UserMessage):
            out.append({"role": "user", "content": m.content or ""})
        elif isinstance(m, AssistantMessage):
            d = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                d["tool_calls"] = [{"type": "function", "id": tc.id or f"call_{i}",
                                    "function": {"name": tc.name, "arguments": tc.arguments}}
                                   for i, tc in enumerate(m.tool_calls)]  # fmt: skip
            out.append(d)
        elif isinstance(m, ToolMessage):
            out.append({"role": "tool", "content": m.content or "", "tool_call_id": m.id})
    return out


def _tools(env: AgentGymEnv) -> list[dict]:
    """The agent's tool schemas, without the gym's own ``done`` tool (the served agent never sees it)."""
    return [t.openai_schema for t in env._get_tools() if t.name != "done"]


def _coerce(action: str, schemas: dict[str, dict]) -> str:
    """Cast a JSON tool call's arguments to the types its schema declares (the agent's parser reads every scalar as
    JSON, so an id "7" arrives as 7); other actions pass through."""
    try:
        call = json.loads(action)
    except ValueError:
        return action
    if not isinstance(call, dict) or "name" not in call:
        return action
    props = ((schemas.get(call["name"]) or {}).get("parameters") or {}).get("properties") or {}
    args = dict(call.get("arguments") or {})
    for k, v in list(args.items()):
        t = (props.get(k) or {}).get("type")
        try:
            if t == "string" and not isinstance(v, str):
                args[k] = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
            elif t == "integer" and isinstance(v, str):
                args[k] = int(v)
            elif t == "number" and isinstance(v, str):
                args[k] = float(v)
            elif t == "boolean" and isinstance(v, str):
                args[k] = v.strip().lower() == "true"
            elif t in ("array", "object") and isinstance(v, str):
                args[k] = json.loads(v)
        except (ValueError, TypeError):
            pass
    return json.dumps({"name": call["name"], "arguments": args})


def handle(req: dict) -> dict:
    eid, op = req.get("eid"), req.get("op")
    try:
        if op == "reset":
            env = AgentGymEnv(domain=DOMAIN, task_id=req["task_id"], max_steps=MAX_STEPS, user_llm=USER_MODEL,
                              user_llm_args={"api_base": req["user_base"], "api_key": "none", "temperature": 0.0,
                                             # 11-21: bound each user-simulator call (a hung call blocked a whole step)
                                             "timeout": float(os.environ.get("S3_USER_TIMEOUT", "120")),
                                             "num_retries": int(os.environ.get("S3_USER_RETRIES", "2"))})  # fmt: skip
            with _lock:
                _episodes[eid] = env
            env.reset()
            done = env._simulation_done.is_set()
            system = SYSTEM_PROMPT.format(domain_policy=env._get_policy(), agent_instruction=AGENT_INSTRUCTION)
            return dict(eid=eid, ok=True, messages=_chat(env._agent.observation), system=system, tools=_tools(env),
                        done=done, reward=env._get_reward()[0] if done else None)  # fmt: skip
        if op == "step":
            env = _episodes[eid]
            schemas = {t["function"]["name"]: t["function"] for t in _tools(env)}
            _, reward, done, _, _ = env.step(_coerce(req["action"], schemas))
            return dict(eid=eid, ok=True, messages=_chat(env._agent.observation), done=bool(done),
                        reward=float(reward) if done else None)  # fmt: skip
        if op == "close":
            with _lock:
                _episodes.pop(eid, None)
            return dict(eid=eid, ok=True)
        return dict(eid=eid, ok=False, error=f"unknown op {op}")
    except Exception as e:  # an episode error ends that episode with reward 0 (logged by the trainer)
        return dict(eid=eid, ok=False, done=True, reward=0.0, error=f"{type(e).__name__}: {e}"[:500])


def main() -> None:
    pool = ThreadPoolExecutor(max_workers=int(os.environ.get("S3_THREADS", "64")))

    def run(line: str) -> None:
        res = handle(json.loads(line))
        with _out:
            sys.stdout.write(json.dumps(res) + "\n")
            sys.stdout.flush()

    for line in sys.stdin:
        if line.strip():
            pool.submit(run, line)
    pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
