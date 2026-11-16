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

"""The anchored-RLVR Automodel policy worker: NeMo-RL's ``AutomodelPolicyWorker`` (through its documented extension
point, ``policy.worker_extension_cls_fqn``) with three changes for LoRA runs.

- LoRA merge under activation checkpointing. ``checkpoint_wrapper`` puts ``_checkpoint_wrapped_module.`` in names
  but not in ``state_dict`` keys, so NeMo-RL v0.8's ``_maybe_merge_lora_weight`` finds no LoRA module and refits vLLM
  with the unmerged base (fixed upstream after v0.8.0). Modules are looked up keyed as ``state_dict`` keys.
- LoRA-only refit (scope ``lora``). The colocated refit streams every tensor each step, a large share of the step
  time, although only the LoRA-wrapped linears change. NeMo-RL starts training-time vLLM from
  dummy weights, so the runner primes it once with a full refit (``runner.prime_lora_only_refit``) and switches the
  workers to the LoRA-wrapped linears with ``set_refit_scope``; both scopes use NeMo-RL's merge and naming helpers.
- ``zero_reference_lora_b``: Stage 2 from a Stage-1 adapter anchors the KL reference to the base model (runner).

Imported inside the policy workers' virtualenv (NeMo-RL forwards ``PYTHONPATH``); the runner registers the class in
``ACTOR_ENVIRONMENT_REGISTRY`` with the stock worker's interpreter.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import ray
import torch
from nemo_rl.models.policy.workers import automodel_policy_worker as apw
from torch.distributed.tensor import DTensor

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.chunked_logprobs import install as _install_chunked_logprobs

_install_chunked_logprobs()  # chunked training log-probs: no float32 copy of the full logits
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.fused_lm_head import install as _install_fused_lm_head

_install_fused_lm_head()  # the training loss never materialises [B, S, V] logits

STOCK_FQN = "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker"
FQN = "nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.refit_worker.AnchoredAutomodelPolicyWorker"


_AC_WRAPPER = "_checkpoint_wrapped_module."


def state_dict_modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    """``named_modules`` keyed as ``state_dict`` keys are. Activation checkpointing wraps blocks in torch's
    ``checkpoint_wrapper``, whose state-dict hook drops ``_checkpoint_wrapped_module.`` from the keys but not from the
    module names; NeMo-RL v0.8's ``_maybe_merge_lora_weight`` looks modules up by key and so finds no LoRA module (it
    refits the base weights unmerged: vLLM samples from the base model while the trainer learns)."""
    return {name.replace(_AC_WRAPPER, ""): module for name, module in model.named_modules()}


def merged_params(
    model: torch.nn.Module, target_dtype: torch.dtype, *, lora_only: bool = False
) -> Iterator[tuple[str, torch.Tensor]]:
    """NeMo-RL's ``automodel_params_generator`` (LoRA merged, vLLM/HF naming) with the module lookup keyed as
    ``state_dict`` keys; ``lora_only`` keeps the LoRA-wrapped linears alone. Every rank walks the same keys in the same
    order (DTensor gathers are collective)."""
    modules = state_dict_modules(model)
    for name, tensor in model.state_dict().items():
        if name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight"):
            continue
        if lora_only and not (
            name.endswith(".weight") and isinstance(modules.get(name[: -len(".weight")]), apw.LinearLoRA)
        ):
            continue
        full = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        merged = apw._maybe_merge_lora_weight(modules, name, full)
        for fqn, t in apw._maybe_adapt_tensor_to_hf(model, name, merged):
            yield fqn, t.to(apw._refit_tensor_dtype(fqn, t, target_dtype), non_blocking=True).contiguous()


def lora_only_params(model: torch.nn.Module, target_dtype: torch.dtype) -> Iterator[tuple[str, torch.Tensor]]:
    return merged_params(model, target_dtype, lora_only=True)


REFIT_SCOPES = {"lora": lora_only_params, "full": merged_params}


class AnchoredAutomodelPolicyWorkerImpl(apw.AutomodelPolicyWorkerImpl):
    def _refit_params(self) -> Iterator[tuple[str, torch.Tensor]]:
        """The scope set by ``set_refit_scope``, else ``policy.anchored_refit_scope`` ("full" during setup)."""
        scope = getattr(self, "_refit_scope", None) or (getattr(self, "cfg", None) or {}).get(
            "anchored_refit_scope", "lora"
        )
        return REFIT_SCOPES[scope](self.model, self.dtype)

    def set_refit_scope(self, scope: str) -> str:
        """After the priming full refit (runner.prime_lora_only_refit): stream only ``scope`` from now on."""
        if scope not in REFIT_SCOPES:
            raise ValueError(f"unknown refit scope {scope!r}; one of {sorted(REFIT_SCOPES)}")
        self._refit_scope = scope
        return scope

    @torch.no_grad()
    def prepare_refit_info(self, *, refit_payload_mode: str = "hf_export") -> dict[str, Any] | None:
        del refit_payload_mode
        info = {fqn: (t.shape, t.dtype) for fqn, t in self._refit_params()}
        if not info:
            raise RuntimeError("refit: no tensors in scope (no LoRA-wrapped linears in the policy?)")
        return info

    @torch.no_grad()
    def stream_weights_via_ipc_zmq(
        self, buffer_size_bytes: int = 0, kv_scales: dict[str, float] | None = None
    ) -> None:
        if kv_scales is not None:
            raise NotImplementedError("FP8 kvcache is not supported for the Automodel path")
        self.maybe_init_zmq()
        if self.cpu_offload:
            self.model = self.move_to_cuda(self.model)
        from nemo_rl.models.policy.utils import stream_weights_via_ipc_zmq_impl

        stream_weights_via_ipc_zmq_impl(
            params_generator=self._refit_params(),
            buffer_size_bytes=buffer_size_bytes,
            zmq_socket=self.zmq_socket,
            rank=self.rank,
            worker_name=str(self),
        )

    def zero_reference_lora_b(self) -> int:
        """Zero the LoRA ``B`` matrices of this worker's KL reference (-1 without one); the policy keeps its own."""
        state = getattr(self, "reference_model_state_dict", None)
        if state is None:
            return -1
        n = 0
        for key, value in state.items():
            if "lora_B" in key:
                value.zero_()
                n += 1
        return n


@ray.remote(runtime_env=apw.get_runtime_env_for_policy_worker("automodel_policy_worker"))  # pragma: no cover
class AnchoredAutomodelPolicyWorker(AnchoredAutomodelPolicyWorkerImpl):
    pass
