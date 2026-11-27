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

"""Per-turn reply cap for Stage 2 (thinking ON).

NeMo-RL gives every rollout turn the same ``max_new_tokens``. Stage 2 runs two turns -- the thinking (up to the
thinking cap), then the reply -- and the recipe caps the reply separately. The environment marks the reply turn by
returning a sentinel stop string that carries the cap (``reply_cap_marker``); this vLLM worker (NeMo-RL's async worker
through its extension point, ``policy.generation.worker_extension_cls_fqn``) removes the sentinel before vLLM sees it
and caps that request's new tokens. Nothing else changes; without the sentinel a request is untouched.
"""

from __future__ import annotations

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap import (  # noqa: F401
    apply_min_think,
    apply_nothink,
    apply_reply_cap,
    apply_think_cap,
    has_think_marker,
    reply_cap_marker,
)


def _make_worker_class():
    import ray
    from nemo_rl.distributed.worker_group_utils import get_nsight_config_if_pattern_matches
    from nemo_rl.models.generation.vllm.vllm_worker_async import VllmAsyncGenerationWorkerImpl

    @ray.remote(runtime_env={**get_nsight_config_if_pattern_matches("vllm_async_generation_worker")})  # pragma: no cover
    class AnchoredVllmAsyncGenerationWorker(VllmAsyncGenerationWorkerImpl):
        """NeMo-RL's async vLLM worker with the reply-turn cap (see the module docstring)."""

        def _build_sampling_params(self, *, greedy, stop_strings, max_new_tokens=None):
            # v11f (opt-in): forced-think rollouts hold back the stop tokens (the think close) for min_tokens
            stop_strings, min_think = apply_min_think(stop_strings)
            stop_strings, max_new_tokens = apply_reply_cap(stop_strings, max_new_tokens, int(self.cfg["max_new_tokens"]))
            # v8.1 (opt-in): first-turn thinking cap on a random share of message-row rollouts
            stop_strings, max_new_tokens = apply_think_cap(stop_strings, max_new_tokens, int(self.cfg["max_new_tokens"]))
            params = super()._build_sampling_params(greedy=greedy, stop_strings=stop_strings, max_new_tokens=max_new_tokens)
            if min_think:
                params.min_tokens = int(min_think)
            return params

        async def generate_async(self, data, *args, **kwargs):
            # v8.1 (opt-in): NeMo-RL ends an episode whose turn stopped at its token cap ("truncated"), so a thinking
            # turn cut by the cap never got its reply (reward always 0). For first turns carrying the think-cap
            # sentinel, clear that flag: the environment forces the close and the reply follows, as the recipe intends.
            stops = (data.get("stop_strings") or [None])[0]
            keep_going = has_think_marker(stops)
            # v11 (opt-in): adaptive no-think. The forced close joins the prompt sent to vLLM, then is reported as the
            # first generated token (NeMo-RL slices generated tokens from its own prompt length; input positions carry
            # log-prob 0), so the close is trained with behaviour log-prob 0 and the reply is capped.
            kept, forced = apply_nothink(stops)
            if kept is not stops:
                import copy

                import torch

                data = copy.copy(data)
                if forced is not None:
                    close_id, cap = forced
                    ids, n = data["input_ids"], int(data["input_lengths"][0])
                    new = torch.full((1, max(ids.shape[1], n + 1)), int(self.cfg["_pad_token_id"]), dtype=ids.dtype,
                                     device=ids.device)  # fmt: skip
                    new[0, :n] = ids[0, :n]
                    new[0, n] = close_id
                    data["input_ids"], data["input_lengths"] = new, data["input_lengths"] + 1
                    kept = list(kept or []) + [reply_cap_marker(cap)]
                data["stop_strings"] = [kept]
            async for idx, out in super().generate_async(data, *args, **kwargs):
                if keep_going and "truncated" in out:
                    out["truncated"] = out["truncated"] & False
                if forced is not None:
                    out["generation_lengths"] = out["generation_lengths"] + 1
                yield idx, out

    return AnchoredVllmAsyncGenerationWorker


try:  # the actor class must be importable by its dotted name (NeMo-RL's RayWorkerBuilder imports it)
    AnchoredVllmAsyncGenerationWorker = _make_worker_class()
except ImportError:  # ray / NeMo-RL / vLLM absent (driver without vLLM, unit tests)
    AnchoredVllmAsyncGenerationWorker = None
