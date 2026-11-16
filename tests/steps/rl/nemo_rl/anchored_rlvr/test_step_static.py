# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Static checks for ``steps/rl/nemo_rl/anchored_rlvr``: manifests, configs against the recipe, the runner's hooks."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemotron.steps._runners.nemo_rl import load_nemo_rl_step_config
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import runner
from tests.steps.rl.nemo_rl.anchored_rlvr.reference import REPO, STEP_DIR

OVERLAYS = ["n35_stage1", "n35_stage2"]


def _resolved(name: str, monkeypatch, **env) -> dict:
    for k in ("ANCHORED_TRAIN_JSONL", "ANCHORED_OUTPUT_DIR"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    if not OmegaConf.has_resolver("mul"):
        OmegaConf.register_new_resolver("mul", lambda a, b: a * b)
    cfg = load_nemo_rl_step_config(STEP_DIR / "config" / f"{name}.yaml")
    return OmegaConf.to_container(cfg, resolve=True)


@pytest.mark.parametrize(
    ("step_dir", "name", "launch", "default"),
    [
        (STEP_DIR, "steps/rl/nemo_rl/anchored_rlvr", "ray", "n35_stage2"),
        (REPO / "src/nemotron/steps/data_prep/self_harvest", "steps/data_prep/self_harvest", "python", "default"),
    ],
)
def test_step_static(step_dir: Path, name: str, launch: str, default: str) -> None:
    pytest.importorskip("nemo_runspec")
    from tests.steps._step_helpers import assert_step_static

    assert_step_static(step_dir, expected_name=name, expected_launch=launch, expected_default_config=default)


@pytest.mark.parametrize("name", OVERLAYS)
def test_overlays_resolve_and_keep_the_recipe(name: str, monkeypatch) -> None:
    config = _resolved(name, monkeypatch, ANCHORED_TRAIN_JSONL="/data/stage2.jsonl")
    anchored = runner.prepare_config(config)
    assert "anchored" not in config
    stage = anchored["stage"]
    assert config["grpo"]["adv_estimator"]["name"] == runner.NATIVE_ESTIMATOR_BY_STAGE[stage]
    assert config["env"]["anchored_rlvr"]["thinking"] is (stage == 2)
    assert config["data"]["default"]["processor"] == "anchored_rlvr"
    assert config["data"]["train"]["data_path"] == "/data/stage2.jsonl"
    # the recipe's values survive NeMo-RL v0.8.0's own defaults
    assert config["grpo"]["num_prompts_per_step"] * config["grpo"]["num_generations_per_prompt"] == 128
    assert config["policy"]["train_global_batch_size"] == 64
    assert config["grpo"]["use_leave_one_out_baseline"] is False
    assert config["data"]["shuffle"] is False
    assert config["loss_fn"]["reference_policy_kl_penalty"] == 0.01
    assert (config["loss_fn"]["ratio_clip_min"], config["loss_fn"]["ratio_clip_max"]) == (0.2, 0.28)
    assert config["policy"]["optimizer"]["kwargs"]["lr"] == 2.0e-5
    assert config["policy"]["optimizer"]["kwargs"]["weight_decay"] == 0.0
    # one constant schedule, in the SequentialLR form NeMo-RL's Automodel setup requires (a milestones entry)
    assert [s.get("name") for s in config["policy"]["scheduler"]] == ["torch.optim.lr_scheduler.ConstantLR", None]
    assert config["policy"]["scheduler"][-1]["milestones"] == []
    lora = config["policy"]["automodel_cfg"]["lora_cfg"]
    assert (lora["enabled"], lora["dim"], lora["alpha"], lora["match_all_linear"]) == (True, 64, 128, False)
    # Automodel matches target patterns against full dotted names (nemo_automodel _peft/module_matcher.py): a bare
    # leaf name matches nothing (the optimizer then gets an empty parameter list)
    import re

    def automodel_match(pattern: str, key: str) -> bool:  # module_matcher._compile_wildcard_pattern
        p = re.sub(r"(?<!\.)\*", r".*", pattern)
        p = re.sub(r"\.\*", "(.*)", p)
        return re.compile("^" + p + "$").match(key) is not None

    names = ["model.layers.3.mixer.q_proj", "model.layers.3.mixer.o_proj", "model.layers.0.mixer.in_proj"]
    assert all(any(automodel_match(t, n) for t in lora["target_modules"]) for n in names)
    assert not any(automodel_match(t, "model.layers.0.mixer.out_proj") for t in lora["target_modules"])
    assert config["data"]["train"]["split_validation_size"] == 0
    assert config["policy"]["generation"]["temperature"] == 1.0 and config["policy"]["generation"]["top_p"] == 1.0
    if stage == 2:
        assert config["grpo"]["max_rollout_turns"] == 2
        assert config["policy"]["generation"]["max_new_tokens"] == 6144
    else:  # Stage 1: one OFF answer <= 8,192 tokens
        assert config["grpo"]["max_rollout_turns"] == 1
        assert config["policy"]["generation"]["max_new_tokens"] == 8192
        assert config["policy"]["max_total_sequence_length"] == 20480
        assert (anchored["beta"], anchored["teacher_clip"], anchored["teacher_center"]) == (0.5, 3.0, True)


def test_validate_flags_recipe_changes(monkeypatch) -> None:
    good = _resolved("n35_stage2", monkeypatch)
    for path, value in (
        (("grpo", "use_dynamic_sampling"), True),
        (("grpo", "max_rollout_turns"), 1),
        (("grpo", "adv_estimator", "name"), "grpo"),
        (("loss_fn", "disable_ppo_ratio"), True),
        (("policy", "automodel_cfg", "lora_cfg", "enabled"), False),
    ):
        bad = copy.deepcopy(good)
        node = bad
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(ValueError, match=path[-1]):
            runner.prepare_config(bad)


def test_stage2_from_adapter_warm_starts_on_automodel_only(monkeypatch) -> None:
    config = _resolved("n35_stage2", monkeypatch)
    config["anchored"]["init_adapter"] = "/ckpt/stage1/policy/weights"
    # Automodel: allowed (the runner re-anchors the reference after setup), through NeMo-RL's own warm start
    prepared = copy.deepcopy(config)
    runner.prepare_config(prepared)
    assert prepared["policy"]["automodel_cfg"]["lora_cfg"]["restore_from"] == "/ckpt/stage1/policy/weights"
    monkeypatch.setattr(runner, "uses_megatron", lambda cfg: True)
    with pytest.raises(ValueError, match="Automodel"):
        runner.prepare_config(copy.deepcopy(config))


def test_anchor_reference_to_base_calls_the_worker_method(monkeypatch) -> None:
    import sys
    import types

    calls = []

    def run_all(name):
        calls.append(name)
        return counts

    policy = types.SimpleNamespace(worker_group=types.SimpleNamespace(run_all_workers_single_data=run_all))
    monkeypatch.setitem(sys.modules, "ray", types.SimpleNamespace(get=lambda refs: refs))
    counts = [2, 2]
    assert runner.anchor_reference_to_base(policy) == 2 and calls == ["zero_reference_lora_b"]
    counts = [-1, -1]  # no reference / no LoRA: refuse
    with pytest.raises(RuntimeError, match="lora_B"):
        runner.anchor_reference_to_base(policy)


def _fake_nemo_rl(monkeypatch):
    """Stand-ins for the NeMo-RL pieces refit_worker uses (NeMo-RL is not installed here)."""
    import importlib
    import sys
    import types

    from torch import nn

    class LinearLoRA(nn.Linear):
        pass

    class Impl:
        pass

    apw = types.ModuleType("nemo_rl.models.policy.workers.automodel_policy_worker")
    apw.LinearLoRA, apw.AutomodelPolicyWorkerImpl = LinearLoRA, Impl

    def merge(modules, fqn, t):  # NeMo-RL's _maybe_merge_lora_weight: merges LinearLoRA modules found by name only
        mod = modules.get(fqn[: -len(".weight")]) if fqn.endswith(".weight") else None
        return t + 2.0 * (mod.lora_B.weight @ mod.lora_A.weight) if isinstance(mod, LinearLoRA) else t

    apw._maybe_merge_lora_weight = merge
    apw._maybe_adapt_tensor_to_hf = lambda model, fqn, t: [(fqn, t)]
    apw._refit_tensor_dtype = lambda fqn, t, dtype: dtype
    apw.get_runtime_env_for_policy_worker = lambda name: {}
    workers = types.ModuleType("nemo_rl.models.policy.workers")
    workers.automodel_policy_worker = apw
    streamed = {}
    utils = types.ModuleType("nemo_rl.models.policy.utils")
    utils.stream_weights_via_ipc_zmq_impl = lambda params_generator, **kw: streamed.update(dict(params_generator))
    registry = types.ModuleType("nemo_rl.distributed.ray_actor_environment_registry")
    registry.ACTOR_ENVIRONMENT_REGISTRY = {
        "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker": "venv"
    }
    venvs = types.ModuleType(
        "nemo_rl.utils.venvs"
    )  # NeMo-RL: venv at NEMO_RL_VENV_DIR/<venv_name>, returns its python
    venvs.create_local_venv_on_each_node = lambda spec, venv_name: f"/opt/ray_venvs/{venv_name}/bin/python"
    monkeypatch.setitem(sys.modules, "nemo_rl.utils", types.ModuleType("nemo_rl.utils"))
    monkeypatch.setitem(sys.modules, venvs.__name__, venvs)
    for name, mod in {
        "nemo_rl": types.ModuleType("nemo_rl"),
        "nemo_rl.models": types.ModuleType("nemo_rl.models"),
        "nemo_rl.models.policy": types.ModuleType("nemo_rl.models.policy"),
        "nemo_rl.models.policy.workers": workers,
        apw.__name__: apw,
        utils.__name__: utils,
        "nemo_rl.distributed": types.ModuleType("nemo_rl.distributed"),
        registry.__name__: registry,
        "ray": types.SimpleNamespace(remote=lambda **kw: lambda cls: cls),
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.refit_worker", raising=False)
    rw = importlib.import_module("nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.refit_worker")
    return rw, LinearLoRA, streamed, registry


def test_anchored_worker_refits_only_the_lora_linears(monkeypatch) -> None:
    """prepare_refit_info and the refit stream cover only the LoRA-wrapped linears (merged); frozen tensors stay out.
    The block is wrapped for activation checkpointing as Automodel does (torch checkpoint_wrapper): module names carry
    `_checkpoint_wrapped_module`, state-dict keys do not, and the LoRA linear must still be found and merged."""
    import torch
    from torch import nn
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    rw, linear_lora, streamed, _ = _fake_nemo_rl(monkeypatch)
    model = nn.Module()
    model.attn = nn.Module()
    model.attn.q_proj = linear_lora(2, 2, bias=False)
    model.attn.q_proj.lora_A, model.attn.q_proj.lora_B = nn.Linear(2, 1, bias=False), nn.Linear(1, 2, bias=False)
    model.attn = checkpoint_wrapper(model.attn)
    model.experts = nn.Linear(2, 2, bias=False)
    assert "attn._checkpoint_wrapped_module.q_proj" in dict(model.named_modules())
    w = object.__new__(rw.AnchoredAutomodelPolicyWorkerImpl)
    w.model, w.dtype, w.cpu_offload, w.zmq_socket, w.rank = model, torch.bfloat16, False, None, 0
    w.maybe_init_zmq = lambda: None
    info = w.prepare_refit_info(refit_payload_mode="hf_export")
    assert set(info) == {"attn.q_proj.weight"} and info["attn.q_proj.weight"][1] == torch.bfloat16
    with torch.no_grad():
        model.attn.q_proj.lora_B.weight.fill_(1.0)
    w.stream_weights_via_ipc_zmq(buffer_size_bytes=1)
    m = model.attn.q_proj
    assert set(streamed) == {"attn.q_proj.weight"}
    assert torch.equal(
        streamed["attn.q_proj.weight"], (m.weight + 2.0 * m.lora_B.weight @ m.lora_A.weight).to(torch.bfloat16)
    )
    w.cfg = {"anchored_refit_scope": "full"}  # every tensor, the LoRA linear merged
    streamed.clear()
    assert set(w.prepare_refit_info()) == {"attn.q_proj.weight", "experts.weight"}
    w.stream_weights_via_ipc_zmq(buffer_size_bytes=1)
    assert torch.equal(
        streamed["attn.q_proj.weight"], (m.weight + 2.0 * m.lora_B.weight @ m.lora_A.weight).to(torch.bfloat16)
    )
    assert torch.equal(streamed["experts.weight"], model.experts.weight.to(torch.bfloat16))
    w.reference_model_state_dict = {
        "attn.q_proj.weight": torch.ones(2, 2),
        "attn.q_proj.lora_B.weight": torch.ones(2, 1),
    }
    assert w.zero_reference_lora_b() == 1 and not w.reference_model_state_dict["attn.q_proj.lora_B.weight"].any()


def test_use_anchored_worker_registers_the_extension(monkeypatch) -> None:
    rw, _, _, registry = _fake_nemo_rl(monkeypatch)
    cfg = {}
    runner.use_anchored_worker(cfg)
    # the extension runs in the stock worker's prebuilt venv, never one named after (and built for) the extension class
    assert cfg["worker_extension_cls_fqn"] == rw.FQN
    assert registry.ACTOR_ENVIRONMENT_REGISTRY[rw.FQN] == f"/opt/ray_venvs/{rw.STOCK_FQN}/bin/python"
    assert runner.STOCK_AUTOMODEL_WORKER_FQN == rw.STOCK_FQN  # the runner's copies of the names match the worker's
    import sys

    sys.modules.pop("nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.refit_worker", None)
    runner.use_anchored_worker({})  # the driver never imports refit_worker (nemo_automodel lives in the worker venv)
    assert "nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.refit_worker" not in sys.modules


def test_hooks_swap_estimator_and_mask() -> None:
    class Grpo:
        @staticmethod
        def _create_advantage_estimator(master_config):
            raise AssertionError("native estimator must not be built")

        @staticmethod
        def _apply_configured_message_level_advantage_penalties(train_data, message_logs, master_config, log_config):
            return "penalised"

    class Estimator:
        def __init__(self):
            self.masked = False

        def apply_sample_mask(self, train_data):
            self.masked = True

    est = Estimator()
    runner.install_hooks(Grpo, est)
    assert Grpo._create_advantage_estimator(object()) is est
    assert Grpo._apply_configured_message_level_advantage_penalties({}, [], None) == "penalised"
    assert est.masked


def test_prime_lora_only_refit_order(monkeypatch) -> None:
    """vLLM starts from dummy weights: one full refit, sleep, switch the workers' scope, then the partial manifest."""
    import sys
    import types

    calls = []
    fake_ray = types.ModuleType("ray")
    fake_ray.get = lambda x: x
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    class Grpo:
        @staticmethod
        def refit_policy_generation(policy, gen, colocated):
            calls.append(("refit", policy.scope, colocated))

    class WG:
        def __init__(self, policy):
            self.policy = policy

        def run_all_workers_single_data(self, method, *args, scope):
            assert method == "set_refit_scope" and not args  # NeMo-RL asserts kwargs only (#582)
            self.policy.scope = scope
            calls.append(("scope", scope))
            return [scope]

    class Policy:
        scope = "full"

        def __init__(self):
            self.worker_group = WG(self)

        def prepare_refit_info(self, refit_payload_mode):
            calls.append(("info", self.scope, refit_payload_mode))
            return {"q.weight": self.scope}

        def prepare_for_training(self):
            calls.append(("onload",))

    class Gen:
        def finish_generation(self):
            calls.append(("sleep",))

        def get_refit_payload_mode(self):
            return "hf_export"

        def prepare_refit_info(self, info):
            calls.append(("manifest", info))

    runner.prime_lora_only_refit(Grpo, Policy(), Gen(), "lora")
    # the partial manifest is built before the refit (after it the colocated policy is offloaded to CPU)
    assert calls == [
        ("scope", "lora"),
        ("info", "lora", "hf_export"),
        ("scope", "full"),
        ("refit", "full", True),
        ("sleep",),
        ("onload",),
        ("scope", "lora"),
        ("manifest", {"q.weight": "lora"}),
    ]


def test_refit_scope_switch(monkeypatch) -> None:
    rw, _, _, _ = _fake_nemo_rl(monkeypatch)
    w = object.__new__(rw.AnchoredAutomodelPolicyWorkerImpl)
    w.cfg = {"anchored_refit_scope": "full"}
    assert w.set_refit_scope("lora") == "lora" and w._refit_scope == "lora"
    import pytest

    with pytest.raises(ValueError):
        w.set_refit_scope("bogus")


# The Qwen3.6 and Gemma 4 overlays may differ from Nemotron's only in model identity and backend; every recipe setting
# and limit is shared.
IDENTITY = {
    ("anchored", "family"), ("policy", "model_name"), ("policy", "tokenizer", "name"), ("policy", "hf_config_overrides"),
    ("policy", "automodel_cfg"), ("policy", "generation", "vllm_kwargs"), ("data", "train", "data_path"),
    ("logger", "wandb", "name"),
}


def _flat(d: dict, prefix: tuple = ()) -> dict:
    out = {}
    for k, v in d.items():
        key = prefix + (k,)
        if any(key[: len(i)] == i for i in IDENTITY):
            continue
        out.update(_flat(v, key) if isinstance(v, dict) else {key: v})
    return out


@pytest.mark.parametrize("family", ["qwen36", "gemma4"])
@pytest.mark.parametrize("stage", [1, 2])
def test_other_families_share_every_limit(family: str, stage: int, monkeypatch) -> None:
    ref = _flat(_resolved(f"n35_stage{stage}", monkeypatch))
    got = _flat(_resolved(f"{family}_stage{stage}", monkeypatch))
    diff = {k: (ref.get(k), got.get(k)) for k in set(ref) | set(got) if ref.get(k) != got.get(k)}
    assert not diff, diff
    lora = _resolved(f"{family}_stage{stage}", monkeypatch)["policy"]["automodel_cfg"]["lora_cfg"]
    assert (lora["enabled"], lora["dim"], lora["alpha"]) == (True, 64, 128) and lora["target_modules"]
