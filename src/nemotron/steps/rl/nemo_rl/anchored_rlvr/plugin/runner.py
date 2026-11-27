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

"""In-process NeMo-RL (v0.8.0) GRPO runner of the anchored RLVR step.

Follows NeMo-RL's ``examples/run_grpo.py`` (``setup()`` then ``grpo_train()``) on an unmodified NeMo-RL install and
adds the recipe's pieces around it:

- registers the ``anchored_rlvr`` data processor and environment, and keeps the family's think close and end of turn
  visible in decoded text (``processor.show_tokens``) for the environment;
- Stage 2: generation stops at the think close or the end of turn, and NeMo-RL's two-turn rollout lets the
  environment force the close at the thinking cap (``env.py``);
- replaces ``grpo._create_advantage_estimator`` with the recipe's estimator: NeMo-RL validates
  ``grpo.adv_estimator.name`` against its own estimators and has no registry, so the config names the closest native
  one (``gdpo`` for Stage 2, ``grpo`` for Stage 1) and the runner swaps in ``GatedGDPOEstimator`` /
  ``SelfDistillEstimator``;
- wraps ``grpo._apply_configured_message_level_advantage_penalties`` (called right after the advantages) to clear
  ``sample_mask`` for rollouts outside the update.

The recipe's own settings live under the config's ``anchored:`` block, which is removed before NeMo-RL sees it.
"""

from __future__ import annotations

import contextlib
import json
import os
import pprint
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from nemotron.steps._runners.nemo_rl import load_nemo_rl_step_config

NATIVE_ESTIMATOR_BY_STAGE = {1: "grpo", 2: "gdpo"}
"""``grpo.adv_estimator.name`` per stage: the native estimator the recipe's own one replaces."""
NEMO_RL_SETUP_VALUES = 13  # grpo.setup() return arity in NeMo-RL v0.7.0 and v0.8.0
STOCK_AUTOMODEL_WORKER_FQN = "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker"
ANCHORED_WORKER_FQN = "nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.refit_worker.AnchoredAutomodelPolicyWorker"
STOCK_VLLM_ASYNC_WORKER_FQN = "nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker"
REPLY_CAP_WORKER_FQN = "nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.reply_cap_worker.AnchoredVllmAsyncGenerationWorker"


def run_anchored_grpo(*, config_path: Path, overrides: list[str] | None = None) -> None:
    """Run one stage of the anchored RLVR recipe with NeMo-RL GRPO."""
    if not OmegaConf.has_resolver("mul"):
        OmegaConf.register_new_resolver("mul", lambda a, b: a * b)
    config_omega = load_nemo_rl_step_config(Path(config_path), overrides or [])
    print(f"Loaded configuration from: {config_path}")
    if overrides:
        print(f"Overrides: {overrides}")

    from nemo_runspec.config.resolvers import clear_artifact_cache, register_resolvers_from_config

    clear_artifact_cache()
    register_resolvers_from_config(
        config_omega,
        artifacts_key="run",
        mode="pre_init",
        pre_init_patch_http_digest=False,
    )
    config: dict[str, Any] = OmegaConf.to_container(config_omega, resolve=True)
    config.pop("run", None)  # nemotron launcher settings, not NeMo-RL's
    anchored = prepare_config(config)
    _maybe_chdir_to_nemo_rl_workdir()
    _patch_wandb(config)

    from nemo_rl.algorithms import grpo
    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.data.utils import setup_response_data
    from nemo_rl.distributed.virtual_cluster import init_ray
    from nemo_rl.models.generation import configure_generation_config
    from nemo_rl.utils.logger import get_next_experiment_dir

    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import env as anchored_env
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import processor as anchored_processor

    stage, family = anchored["stage"], anchored["family"]
    anchored_processor.register(stage=stage, family=family, think_cap=anchored.get("think_cap_msg"),
                                v11=anchored.get("v11") or None)
    if anchored.get("v11"):
        print(f"v11 (adaptive no-think, reply length, speak-before-tools): {anchored['v11']}")
    if anchored.get("think_cap_msg"):
        print(f"think cap on message rows (v8.1): {anchored['think_cap_msg']}")
    anchored_env.register()

    master_config = grpo.MasterConfig(**config)
    master_config.logger["log_dir"] = get_next_experiment_dir(master_config.logger["log_dir"])
    print(f"Using log directory: {master_config.logger['log_dir']}")

    init_ray()
    if os.environ.get("ANCHORED_PREPARE_NODES") == "1":
        prepare_nodes()
    tokenizer = get_tokenizer(master_config.policy["tokenizer"])
    anchored_processor.show_tokens(tokenizer, family)
    close_id, eot_id = anchored_processor.special_ids(tokenizer, family)
    if stage == 2:  # turn 1 ends on the close, the end of turn or the thinking cap; turn 2 is the reply
        master_config.policy["generation"]["stop_token_ids"] = [close_id, eot_id]
    master_config.policy["generation"] = configure_generation_config(master_config.policy["generation"], tokenizer)
    dataset, val_dataset, task_to_env, val_task_to_env = setup_response_data(
        tokenizer, master_config.data, master_config.env
    )
    estimator = build_estimator(anchored, config, pad_id=tokenizer.pad_token_id or 0, close_id=close_id)
    install_hooks(grpo, estimator)
    if anchored.get("kl_split"):
        use_split_kl_loss(grpo)
        print(f"split KL: {anchored['kl_split']} (loss_fn.reference_policy_kl_penalty = default; per-row ratio)")

    policy_cfg = master_config.policy
    refit_scope = "full"
    if (
        anchored.get("lora_only_refit", True)
        and (policy_cfg.get("automodel_cfg") or {}).get("lora_cfg", {}).get("enabled")
        and policy_cfg["generation"].get("colocated", {}).get("enabled")
    ):
        use_anchored_worker(policy_cfg)
        refit_scope = anchored.get("refit_scope", "lora")
        # setup's manifest handshake is the full model: vLLM starts from dummy weights (see prime_lora_only_refit)
        policy_cfg["anchored_refit_scope"] = "full"
        print(f"policy worker: {policy_cfg['worker_extension_cls_fqn']} (vLLM refit scope: {refit_scope})")
    if anchored.get("stage") == 2 and anchored.get("reply_cap"):
        use_reply_cap_worker(policy_cfg["generation"])
        print(f"vLLM worker: {policy_cfg['generation']['worker_extension_cls_fqn']} (reply cap {anchored['reply_cap']})")
    print("Final config:")
    pprint.pprint(master_config)
    out = grpo.setup(master_config, tokenizer, dataset, val_dataset)
    if len(out) != NEMO_RL_SETUP_VALUES:
        raise RuntimeError(f"grpo.setup returned {len(out)} values; this runner targets NeMo-RL v0.8.0")
    (policy, policy_generation, _gym, _cluster, dataloader, val_dataloader, loss_fn, logger, checkpointer,
     grpo_state, master_config, _teachers, _aliases) = out  # fmt: skip
    if hasattr(estimator, "policy"):
        estimator.policy = policy
    if anchored.get("fused_lm_head", True) and not uses_megatron(config):
        # the Automodel worker's lm_head returns next-token log-probs for the training loss
        # (plugin/fused_lm_head.py); NeMo-RL's prepare_loss_input then uses them as is
        loss_fn.use_fused_linear_logprobs = True
        print("training loss: fused lm_head log-probs (no [B, S, V] logits)")
    if stage == 2 and anchored.get("init_adapter"):
        zeroed = anchor_reference_to_base(policy)
        print(f"KL reference anchored to the base model: lora_B zeroed in {zeroed} reference tensors per worker")
    if refit_scope != "full":
        prime_lora_only_refit(grpo, policy, policy_generation, refit_scope)
        print(f"vLLM primed with the full merged model; later refits: scope {refit_scope}")
    log_metrics_jsonl(logger, Path(master_config.logger["log_dir"]) / "metrics.jsonl")

    print(f"Running anchored RLVR stage {stage} ({family}) with synchronous GRPO")
    # v0.8.0's CheckpointManager is a context manager (it drains async saves on exit).
    with checkpointer if hasattr(checkpointer, "__enter__") else contextlib.nullcontext():
        grpo.grpo_train(
            policy,
            policy_generation,
            dataloader,
            val_dataloader,
            tokenizer,
            loss_fn,
            task_to_env,
            val_task_to_env,
            logger,
            checkpointer,
            grpo_state,
            master_config,
        )


def prepare_config(config: dict[str, Any]) -> dict[str, Any]:
    """Pop the ``anchored:`` block, fill the environment block, and validate (raises with every problem)."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.processor import LAYOUTS

    anchored = dict(config.pop("anchored", None) or {})
    stage, family = anchored.get("stage"), anchored.get("family")
    if family in LAYOUTS:
        env_cfg = config.setdefault("env", {}).setdefault("anchored_rlvr", {})
        env_cfg.setdefault("thinking", stage == 2)
        env_cfg.setdefault("close_text", LAYOUTS[family].think_close)
        env_cfg.setdefault("eot_text", LAYOUTS[family].eot)
        if stage == 2 and anchored.get("reply_cap"):
            env_cfg.setdefault("reply_cap", int(anchored["reply_cap"]))
    if anchored.get("kl_split") and isinstance(anchored["kl_split"], dict) and "default" in anchored["kl_split"]:
        # the loss's scalar coefficient is the default; other rows scale it per rollout (plugin/kl_split.py)
        config.setdefault("loss_fn", {})["reference_policy_kl_penalty"] = float(anchored["kl_split"]["default"])
    if anchored.get("init_adapter"):
        apply_init_adapter(config, anchored["init_adapter"])
    problems = validate_config(config, anchored)
    if problems:
        raise ValueError("anchored RLVR config would change the recipe:\n  - " + "\n  - ".join(problems))
    return anchored


def apply_init_adapter(config: dict[str, Any], init_adapter: str) -> None:
    """Start from an existing adapter through NeMo-RL's own LoRA warm start (Automodel ``lora_cfg.restore_from``: a
    PEFT dir with ``adapter_model.safetensors`` + ``adapter_config.json``; Megatron ``peft.restore_from``)."""
    policy = config.setdefault("policy", {})
    if uses_megatron(config):
        policy["megatron_cfg"].setdefault("peft", {})["restore_from"] = str(init_adapter)
    else:
        policy.setdefault("automodel_cfg", {}).setdefault("lora_cfg", {})["restore_from"] = str(init_adapter)


def validate_config(config: dict[str, Any], anchored: dict[str, Any]) -> list[str]:
    """Every setting that would silently change the recipe (empty when the config is faithful)."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.processor import LAYOUTS

    problems: list[str] = []
    stage = anchored.get("stage")
    if stage not in NATIVE_ESTIMATOR_BY_STAGE:
        return [f"anchored.stage must be 1 or 2, got {stage!r}"]
    if anchored.get("family") not in LAYOUTS:
        problems.append(f"anchored.family must be one of {sorted(LAYOUTS)}, got {anchored.get('family')!r}")
    grpo_cfg, loss = config.get("grpo", {}), config.get("loss_fn", {})
    adv = grpo_cfg.get("adv_estimator") or {}
    if adv.get("name") != NATIVE_ESTIMATOR_BY_STAGE[stage]:
        problems.append(
            f"grpo.adv_estimator.name must be {NATIVE_ESTIMATOR_BY_STAGE[stage]!r} for stage {stage} (the runner "
            f"replaces it with the recipe's estimator), got {adv.get('name')!r}"
        )
    for key, want in (
        ("use_dynamic_sampling", False),
        ("overlong_filtering", False),
        ("seq_logprob_error_threshold", None),
        ("invalid_tool_call_advantage", None),
        ("malformed_thinking_advantage", None),
        ("advantage_clip_low", None),
        ("advantage_clip_high", None),
    ):
        if grpo_cfg.get(key, want) != want:
            problems.append(f"grpo.{key} must be {want!r}, got {grpo_cfg.get(key)!r}")
    turns = int(grpo_cfg.get("max_rollout_turns", 1))
    if turns != (2 if stage == 2 else 1):
        problems.append(f"grpo.max_rollout_turns must be {2 if stage == 2 else 1} for stage {stage}, got {turns}")
    if (grpo_cfg.get("async_grpo") or {}).get("enabled"):
        problems.append("grpo.async_grpo.enabled must be false (the recipe is on-policy and synchronous)")
    for block in ("reward_shaping", "reward_scaling"):
        if (grpo_cfg.get(block) or {}).get("enabled"):
            problems.append(f"grpo.{block}.enabled must be false")
    for key, value in (config.get("reward_penalties") or {}).items():
        if key.startswith("penalize_") and value:
            problems.append(f"reward_penalties.{key} must be false")
    for key, want in (
        ("force_on_policy_ratio", False),
        ("use_kl_in_reward", False),
        ("disable_ppo_ratio", False),
        ("token_level_loss", True),
        ("sequence_level_importance_ratios", False),
        ("use_on_policy_kl_approximation", False),
        ("use_cispo", False),
        ("seq_logprob_error_in_loss", False),
        ("reference_policy_kl_type", "k3"),
    ):
        if loss.get(key, want) != want:
            problems.append(f"loss_fn.{key} must be {want!r}, got {loss.get(key)!r}")
    policy = config.get("policy", {})
    if uses_megatron(config):
        mg = policy["megatron_cfg"]
        if not (mg.get("peft") or {}).get("enabled"):
            problems.append("policy.megatron_cfg.peft.enabled must be true (LoRA)")
        if mg.get("activation_checkpointing"):
            problems.append(
                "policy.megatron_cfg.activation_checkpointing must be false: with a frozen base, full recompute gave "
                "the LoRA adapters zero gradients (NeMo-RL v0.7.0)"
            )
    elif not ((policy.get("automodel_cfg") or {}).get("lora_cfg") or {}).get("enabled"):
        problems.append("policy.automodel_cfg.lora_cfg.enabled must be true (LoRA)")
    if anchored.get("init_adapter") and stage == 2 and uses_megatron(config):
        # NeMo-RL snapshots the reference policy after the warm start, so it would include the Stage-1 adapter. On
        # Automodel the runner re-anchors it to the base (anchor_reference_to_base); Megatron keeps it elsewhere.
        problems.append(
            "anchored.init_adapter with stage 2 needs the Automodel backend: the runner anchors the KL reference "
            "to the base model there only"
        )
    if anchored.get("kl_split") is not None:
        from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.kl_split import check_kl_split

        if stage != 2:
            problems.append("anchored.kl_split applies to stage 2 only")
        problems.extend(check_kl_split(anchored["kl_split"]))
    tc = anchored.get("think_cap_msg")
    if tc:
        if stage != 2:
            problems.append("anchored.think_cap_msg applies to stage 2 only")
        if not anchored.get("reply_cap"):
            problems.append("anchored.think_cap_msg needs anchored.reply_cap (its vLLM worker applies the cap)")
        try:
            ok = int(tc["cap"]) > 0 and 0.0 < float(tc["frac"]) <= 1.0
        except (TypeError, ValueError, KeyError):
            ok = False
        if not ok:
            problems.append(f"anchored.think_cap_msg must be {{cap: int > 0, frac: (0, 1]}}, got {tc!r}")
    problems.extend(check_v11(anchored))
    if stage == 1 and float(anchored.get("beta", 0.5)) and float(loss.get("reference_policy_kl_penalty", 0.0)) <= 0:
        problems.append(
            "Stage 1's teacher is NeMo-RL's reference policy: loss_fn.reference_policy_kl_penalty must be > 0"
        )
    return problems


def use_anchored_worker(policy_cfg: Any) -> None:
    """Run the policy as ``refit_worker.AnchoredAutomodelPolicyWorker`` (LoRA-only refit, reference zeroing) through
    NeMo-RL's extension point: registered under the stock Automodel worker's environment, named in
    ``policy.worker_extension_cls_fqn``."""
    from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY
    from nemo_rl.utils.venvs import create_local_venv_on_each_node

    # NeMo-RL names a worker's venv after its actor class (NEMO_RL_VENV_DIR/<fqn>), so registering the stock `uv run`
    # spec under the extension's name builds a second venv from scratch on every node, which can stall startup.
    # Resolve the stock worker's own venv (prebuilt in the image: "Using existing venv") and register its interpreter,
    # which NeMo-RL uses as-is. Names only: refit_worker imports nemo_automodel, present in that venv, not the driver.
    stock = ACTOR_ENVIRONMENT_REGISTRY[STOCK_AUTOMODEL_WORKER_FQN]
    ACTOR_ENVIRONMENT_REGISTRY[ANCHORED_WORKER_FQN] = create_local_venv_on_each_node(stock, STOCK_AUTOMODEL_WORKER_FQN)
    policy_cfg["worker_extension_cls_fqn"] = ANCHORED_WORKER_FQN


def use_reply_cap_worker(generation_cfg: Any) -> None:
    """Run vLLM as ``reply_cap_worker.AnchoredVllmAsyncGenerationWorker`` (Stage 2 per-turn reply cap) through
    NeMo-RL's extension point, registered under the stock async worker's prebuilt venv (as ``use_anchored_worker``)."""
    from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY
    from nemo_rl.utils.venvs import create_local_venv_on_each_node

    if not generation_cfg.get("vllm_cfg", {}).get("async_engine"):
        raise ValueError("anchored.reply_cap needs policy.generation.vllm_cfg.async_engine: true")
    stock = ACTOR_ENVIRONMENT_REGISTRY[STOCK_VLLM_ASYNC_WORKER_FQN]
    ACTOR_ENVIRONMENT_REGISTRY[REPLY_CAP_WORKER_FQN] = create_local_venv_on_each_node(stock, STOCK_VLLM_ASYNC_WORKER_FQN)
    generation_cfg["worker_extension_cls_fqn"] = REPLY_CAP_WORKER_FQN


def prime_lora_only_refit(grpo: Any, policy: Any, policy_generation: Any, scope: str) -> None:
    """Switch the colocated refit to a partial scope (``lora``: the LoRA-wrapped linears only).

    NeMo-RL starts training-time vLLM from dummy weights (``configure_generation_config`` forces
    ``load_format: dummy``) and relies on every refit carrying the whole model, so a partial refit leaves the rest
    random. Prime vLLM once with NeMo-RL's own full refit (the setup handshake declared the full manifest), put it
    back to sleep (level 1 keeps the weights), then re-run the ``prepare_refit_info`` handshake with the partial
    manifest; grpo_train's refits stream only that scope from then on."""
    import ray

    def set_scope(value: str) -> None:
        ray.get(policy.worker_group.run_all_workers_single_data("set_refit_scope", scope=value))

    # The partial manifest is built first, while the policy is on the GPU: the colocated refit ends with
    # offload_after_refit (policy on CPU), where the DTensor gathers have no backend.
    set_scope(scope)
    partial_info = policy.prepare_refit_info(refit_payload_mode=policy_generation.get_refit_payload_mode())
    set_scope("full")
    grpo.refit_policy_generation(policy, policy_generation, True)
    policy_generation.finish_generation()
    # the colocated refit ended with offload_after_refit (policy on CPU); grpo_train's first refit streams from the
    # policy as setup left it, on the GPU
    policy.prepare_for_training()
    set_scope(scope)
    policy_generation.prepare_refit_info(partial_info)


def anchor_reference_to_base(policy: Any) -> int:
    """Stage 2 from a Stage-1 adapter: NeMo-RL captured each worker's KL reference after the LoRA warm start
    (``lora_cfg.restore_from``), so it holds the Stage-1 adapter. Zero its LoRA ``B`` matrices on every worker
    (``AnchoredAutomodelPolicyWorker.zero_reference_lora_b``) so the reference is the base model, as in the recipe; the
    policy keeps the Stage-1 adapter. Raises if nothing was zeroed (no LoRA in the reference) or workers disagree."""
    import ray

    counts = ray.get(policy.worker_group.run_all_workers_single_data("zero_reference_lora_b"))
    if not counts or min(counts) <= 0 or len(set(counts)) != 1:
        raise RuntimeError(f"could not anchor the KL reference to the base model: lora_B tensors per worker {counts}")
    return counts[0]


def check_v11(anchored: dict[str, Any]) -> list[str]:
    """Problems with the opt-in ``anchored.v11`` block (empty when unset or valid)."""
    v = anchored.get("v11")
    if not v:
        return []
    out = []
    if anchored.get("stage") != 2:
        out.append("anchored.v11 applies to stage 2 only")
    if not anchored.get("agent_signals"):
        out.append("anchored.v11 needs anchored.agent_signals (its rewards sit on the agent-signal path)")
    unknown = set(v) - {"nothink", "reply_len", "pre_tool", "budget", "dup_call", "empty_penalty"}
    if unknown:
        out.append(f"anchored.v11: unsupported keys {sorted(unknown)}")
    nt = v.get("nothink") or {}
    if nt:
        if not anchored.get("reply_cap"):
            out.append("anchored.v11.nothink needs anchored.reply_cap (its vLLM worker forces the close)")
        for k in ("agent", "reason"):
            if not 0.0 <= float(nt.get(k, 0.0)) <= 1.0:
                out.append(f"anchored.v11.nothink.{k} must be in [0, 1]")
    pt = v.get("pre_tool") or {}
    if pt and not str(pt.get("text") or "").strip():
        out.append("anchored.v11.pre_tool needs the instruction text")
    return out


def build_estimator(anchored: dict[str, Any], config: dict[str, Any], *, pad_id: int = 0, close_id: int | None = None):
    """The stage's advantage estimator from the ``anchored`` block and the NeMo-RL config."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.advantage import GatedGDPOEstimator, SelfDistillEstimator

    group = int(config["grpo"]["num_generations_per_prompt"])
    if anchored["stage"] == 2:
        env_cfg = (config.get("env") or {}).get("anchored_rlvr") or {}
        return GatedGDPOEstimator(
            group,
            w_correct=float(anchored.get("w_correct", 1.0)),
            w_speed=float(anchored.get("w_speed", 1.0)),
            close_id=close_id,
            # optional reward adjustments for tool-call rows (advantage.agent_signal_rewards)
            agent_signals=anchored.get("agent_signals") or None,
            close_text=env_cfg.get("close_text"),
            eot_text=env_cfg.get("eot_text"),
            kl_split=anchored.get("kl_split") or None,
            v11=anchored.get("v11") or None,
        )
    return SelfDistillEstimator(
        group,
        beta=float(anchored.get("beta", 0.5)),
        clip=float(anchored.get("teacher_clip", 3.0)),
        center=bool(anchored.get("teacher_center", True)),
        teacher_max_tokens=anchored.get("teacher_max_tokens"),
        max_seq_len=int(config["policy"]["max_total_sequence_length"]),
        pad_multiple=int(config["policy"].get("make_sequence_length_divisible_by") or 1),
        pad_id=pad_id,
    )


def install_hooks(grpo: Any, estimator: Any) -> None:
    """Patch the two NeMo-RL GRPO module functions the recipe needs (see the module docstring)."""
    penalties = grpo._apply_configured_message_level_advantage_penalties

    def create_advantage_estimator(master_config):
        print(f"  ✓ Using anchored advantage estimator ({type(estimator).__name__})")
        return estimator

    def apply_penalties(train_data, message_logs, master_config, log_config=False):
        out = penalties(train_data, message_logs, master_config, log_config)
        estimator.apply_sample_mask(train_data)
        return out

    grpo._create_advantage_estimator = create_advantage_estimator
    grpo._apply_configured_message_level_advantage_penalties = apply_penalties


def use_split_kl_loss(grpo: Any) -> None:
    """Build the loss as ``plugin/kl_split.SplitKLLossFn`` (NeMo-RL's loss with a per-rollout KL factor)."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.kl_split import SplitKLLossFn

    if SplitKLLossFn is None:
        raise RuntimeError("anchored.kl_split needs NeMo-RL's loss module")
    grpo.ClippedPGLossFn = SplitKLLossFn


def log_metrics_jsonl(logger: Any, path: str | Path) -> None:
    """Also append every scalar ``logger.log_metrics`` call to ``path`` as one JSON line ({step, prefix, ...}), with
    the step's ``anchored/*`` metrics on the ``train`` line: a backend-free record of loss, KL, reward, lengths and
    timings for health checks."""
    original = logger.log_metrics
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def log_metrics(metrics, step, prefix="", *args, **kwargs):
        try:
            row = {"step": int(step), "prefix": prefix or ""}
            for k, v in (metrics or {}).items():
                v = v.item() if hasattr(v, "item") and getattr(v, "ndim", 0) == 0 else v
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    row[k] = float(v)
            if prefix == "train" and "loss" in row:
                from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.advantage import STEP_METRICS

                row.update(STEP_METRICS)
                STEP_METRICS.clear()
                keys = ("loss", "kl_penalty", "reward", "anchored/acc", "anchored/closed", "anchored/forced",
                        "anchored/gen_tokens", "anchored/live_share", "anchored/teacher_gap", "anchored/teacher_views",
                        "grad_norm", "token_mult_prob_error", "gen_kl_error", "approx_entropy")  # fmt: skip
                brief = {k: round(row[k], 5) for k in keys if k in row}
                print(f"[anchored] step {row['step']} {json.dumps(brief)}", flush=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except Exception as exc:  # noqa: BLE001 - never let the side log stop training
            print(f"[anchored] metrics.jsonl write failed: {exc!r}", flush=True)
        return original(metrics, step, prefix, *args, **kwargs)

    logger.log_metrics = log_metrics


SCORER_PIP = ["--no-deps", "lm-eval==0.4.8", "langdetect", "immutabledict", "nltk>=3.9.1"]


def prepare_node() -> str:
    """On one Ray node: install the vendored scorer's packages (the IFEval checks) into this python."""
    import socket
    import subprocess
    import sys

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *SCORER_PIP], check=True, capture_output=True)
    subprocess.run([sys.executable, "-c", "import nltk; nltk.download('punkt_tab', quiet=True); "
                    "nltk.download('punkt', quiet=True)"], check=False, capture_output=True)  # fmt: skip
    return f"{socket.gethostname()}: scorer packages ready"


def prepare_nodes() -> None:
    """Run :func:`prepare_node` once on every live Ray node (``ANCHORED_PREPARE_NODES=1``)."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    task = ray.remote(num_cpus=0)(prepare_node)
    nodes = [n["NodeID"] for n in ray.nodes() if n.get("Alive")]
    refs = [task.options(scheduling_strategy=NodeAffinitySchedulingStrategy(n, soft=False)).remote() for n in nodes]
    for line in ray.get(refs):
        print(f"[anchored] node ready: {line}", flush=True)


def uses_megatron(config: dict[str, Any]) -> bool:
    """Whether the policy runs on NeMo-RL's Megatron backend."""
    return bool(((config.get("policy") or {}).get("megatron_cfg") or {}).get("enabled"))


def _maybe_chdir_to_nemo_rl_workdir() -> None:
    workdir = os.environ.get("NEMO_RL_WORKDIR", "/opt/nemo-rl")
    if Path(workdir).is_dir():
        os.chdir(workdir)


def _patch_wandb(config: dict[str, Any]) -> None:
    from nemotron.steps._runners.nemo_rl_grpo_nemo_gym import _patch_wandb as patch

    patch(config)
