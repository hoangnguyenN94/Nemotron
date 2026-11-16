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

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap import apply_reply_cap, reply_cap_marker  # noqa: F401


def _make_worker_class():
    import ray
    from nemo_rl.distributed.worker_group_utils import get_nsight_config_if_pattern_matches
    from nemo_rl.models.generation.vllm.vllm_worker_async import VllmAsyncGenerationWorkerImpl

    @ray.remote(runtime_env={**get_nsight_config_if_pattern_matches("vllm_async_generation_worker")})  # pragma: no cover
    class AnchoredVllmAsyncGenerationWorker(VllmAsyncGenerationWorkerImpl):
        """NeMo-RL's async vLLM worker with the reply-turn cap (see the module docstring)."""

        def _build_sampling_params(self, *, greedy, stop_strings, max_new_tokens=None):
            stop_strings, max_new_tokens = apply_reply_cap(stop_strings, max_new_tokens, int(self.cfg["max_new_tokens"]))
            return super()._build_sampling_params(greedy=greedy, stop_strings=stop_strings, max_new_tokens=max_new_tokens)

    return AnchoredVllmAsyncGenerationWorker


try:  # the actor class must be importable by its dotted name (NeMo-RL's RayWorkerBuilder imports it)
    AnchoredVllmAsyncGenerationWorker = _make_worker_class()
except ImportError:  # ray / NeMo-RL / vLLM absent (driver without vLLM, unit tests)
    AnchoredVllmAsyncGenerationWorker = None
