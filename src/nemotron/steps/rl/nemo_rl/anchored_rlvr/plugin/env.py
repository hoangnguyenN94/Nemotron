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

"""Correctness reward of the anchored RLVR recipe, as a NeMo-RL environment.

The reward is ``c`` in [0, 1] from the vendored scorer (``scoring.py``) on the reply: thinking OFF, the whole
generation; thinking ON, the text after the think close.

Stage 2 reproduces the reference trainer's two-phase rollout with NeMo-RL's multi-turn loop
(``grpo.max_rollout_turns: 2``; generation stops at the think close or the end of turn, at most the thinking cap):

- turn 1 ends on the close: no observation, the model writes its reply in turn 2;
- turn 1 ends on the end of turn inside the thinking: the episode ends unanswered (c = 0);
- turn 1 hits the thinking cap: the close is forced as the observation (environment tokens: no gradient), then the
  reply in turn 2.

The runner makes the close and the end of turn visible in NeMo-RL's decoded text (``processor.show_tokens``), so the
environment sees exactly where each turn stopped.
"""

from __future__ import annotations

from typing import Any

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap import reply_cap_marker
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.scoring import score_reply

ENV_NAME = "anchored_rlvr"
ENV_FQN = "nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.env.AnchoredRewardEnv"


def reply_of(text: str, *, thinking: bool, close_text: str, eot_text: str) -> str | None:
    """The scored reply of a generation's text (every end of turn dropped), or None for no reply.

    Thinking ON: what follows the first close; an end of turn before it means no reply (``scoring.reply_ids``)."""
    if thinking:
        close, eot = text.find(close_text), text.find(eot_text) if eot_text else -1
        if close < 0 or 0 <= eot < close:
            return None
        text = text[close + len(close_text) :]
    return text.replace(eot_text, "") if eot_text else text


def step_one(
    message_log: list[dict[str, Any]], row: dict[str, Any], *, thinking: bool, close_text: str, eot_text: str
) -> tuple[float, str | None]:
    """(c, observation) for one rollout after a turn: observation None ends the episode, else it is appended."""
    turns = [m for m in message_log if m["role"] == "assistant"]
    text = "".join(str(m["content"]) for m in message_log if m["role"] in ("assistant", "environment"))
    if thinking and len(turns) == 1:
        close, eot = text.find(close_text), text.find(eot_text)
        if close < 0 and eot < 0:
            return 0.0, close_text  # thinking cap: force the close, then the reply
        if close >= 0 and eot < 0:
            return 0.0, ""  # closed on its own: the reply follows
    return score_reply(row, reply_of(text, thinking=thinking, close_text=close_text, eot_text=eot_text)), None


def next_stop_strings(observations: list[str | None], reply_cap: int | None) -> list[list[str] | None]:
    """Per rollout, the next turn's stop strings: with a Stage-2 ``reply_cap``, a continuing rollout (its next turn is
    the reply) carries the cap's sentinel for ``reply_cap_worker``; finished rollouts and other configs get None."""
    marker = [reply_cap_marker(reply_cap)] if reply_cap else None
    return [marker if obs is not None else None for obs in observations]


def _make_env_class():
    """The Ray actor class (built only where ray and NeMo-RL are importable)."""
    import ray
    import torch
    from nemo_rl.environments.interfaces import EnvironmentInterface, EnvironmentReturn

    @ray.remote(max_restarts=-1, max_task_retries=-1)  # pragma: no cover
    class AnchoredRewardEnv(EnvironmentInterface):
        """Scores the reply; in Stage 2 also forces the close at the thinking cap (see the module docstring).

        Config: ``thinking`` (bool, Stage 2), ``close_text`` and ``eot_text`` (the family's think close and end of
        turn as decoded text)."""

        def __init__(self, cfg: dict[str, Any]):
            self.cfg = dict(cfg or {})

        def step(self, message_log_batch, metadata) -> EnvironmentReturn:
            kw = {k: self.cfg[k] for k in ("close_text", "eot_text")}
            from concurrent.futures import ThreadPoolExecutor

            # code rows run their unit tests in subprocesses (codeexec), so score the batch on threads
            with ThreadPoolExecutor(max_workers=int(self.cfg.get("score_workers", 16))) as pool:
                out = list(pool.map(lambda a: step_one(a[0], a[1], thinking=bool(self.cfg.get("thinking")), **kw),
                                    zip(message_log_batch, metadata)))  # fmt: skip
            rewards = torch.tensor([c for c, _ in out], dtype=torch.float32)
            return EnvironmentReturn(
                observations=[{"role": "environment", "content": obs or ""} for _, obs in out],
                metadata=list(metadata),
                next_stop_strings=next_stop_strings([obs for _, obs in out], self.cfg.get("reply_cap")),
                rewards=rewards,
                terminateds=torch.tensor([obs is None for _, obs in out], dtype=torch.bool),
                answers=None,
            )

        def global_post_process_and_metrics(self, batch):
            key = next((k for k in ("rewards", "total_reward") if k in batch), None)
            if key is None:
                return batch, {}
            rewards = batch[key]
            return batch, {"accuracy": float(rewards.float().mean()), "num_problems_in_batch": int(rewards.shape[0])}

        def shutdown(self) -> None:
            pass

    return AnchoredRewardEnv


try:  # the actor class must be importable by its dotted name (NeMo-RL's create_env resolves ENV_FQN)
    AnchoredRewardEnv = _make_env_class()
except ImportError:  # ray / NeMo-RL absent (unit tests, data prep)
    AnchoredRewardEnv = None


def register(name: str = ENV_NAME) -> None:
    """Register the environment with NeMo-RL (system python executable, like the math environment)."""
    from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY
    from nemo_rl.distributed.virtual_cluster import PY_EXECUTABLES
    from nemo_rl.environments.utils import ENV_REGISTRY, register_env

    if AnchoredRewardEnv is None:
        raise ImportError("AnchoredRewardEnv needs ray and nemo_rl")
    ACTOR_ENVIRONMENT_REGISTRY.setdefault(ENV_FQN, PY_EXECUTABLES.SYSTEM)
    if name not in ENV_REGISTRY:
        register_env(name, ENV_FQN)
