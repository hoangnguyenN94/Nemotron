# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Static checks for ``steps/sft/megatron_bridge``."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf

from nemo_runspec.config.loader import load_config

from .._step_helpers import assert_step_static, step_dir

STEP_DIR = step_dir(__file__, "sft", "megatron_bridge")


def test_sft_megatron_bridge_static() -> None:
    assert_step_static(
        STEP_DIR,
        expected_name="steps/sft/megatron_bridge",
        expected_launch="torchrun",
        expected_default_config="default",
    )


def test_lightning35_overlay_inherits_default_yaml() -> None:
    cfg = load_config(STEP_DIR / "config" / "lightning35.yaml")
    assert "defaults" not in cfg
    assert cfg.recipe._target_ == (
        "megatron.bridge.recipes.nemotronh.nemotron_3_5_lightning_sft_config"
    )
    assert cfg.recipe.packed_sequence is None
    assert cfg.hf_model_path is None
    assert cfg.load_hf_weights is False
    assert cfg.model.tensor_model_parallel_size == 2
    assert cfg.model.expert_model_parallel_size == 8
    assert cfg.dataset.seq_length == 4096
    assert cfg.train.micro_batch_size == 1
    assert cfg.train.global_batch_size == 128
    assert cfg.checkpoint.finetune is True
    assert cfg.run.env.container_image == "nvcr.io/nvidia/nemo:26.08"
    assert OmegaConf.select(cfg, "logger.wandb_exp_name") is not None



def test_nano4b_mr_vi_config_is_standalone_full_sft_at_8k() -> None:
    from omegaconf import OmegaConf

    step = STEP_DIR
    cfg = load_config(step / "config" / "nano4b_mr_vi.yaml")
    packing = load_config(step.parents[1] / "data_prep" / "sft_packing" / "config" / "nano4b_mr_vi.yaml")

    assert dict(cfg.recipe) == {
        "_target_": "megatron.bridge.recipes.nemotronh.nemotron_3_nano_4b.nemotron_3_nano_4b_sft_config"
    }
    assert OmegaConf.select(cfg, "peft") is None
    assert cfg.hf_model_path == packing.tokenizer.model == "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
    assert cfg.load_hf_weights is True
    assert cfg.model.seq_length == cfg.dataset.seq_length == packing.pack_size == 8192
    assert cfg.dataset.packed_sequence_specs.packed_sequence_size == packing.pack_size
    assert cfg.train.global_batch_size == 64
    assert cfg.train.global_batch_size % 8 == 0
    assert cfg.optimizer.lr == 5.0e-6
    assert cfg.scheduler.lr_decay_iters == cfg.train.train_iters
    assert cfg.train.train_iters == 52
    assert cfg.model.recompute_granularity == "full"
    assert cfg.hf_load.inherit_save_as_load is False
    assert cfg.hf_load.clear_pretrained_checkpoint is False
    assert cfg.checkpoint.also_save_hf_checkpoint is True
    assert cfg.run.env.container_image == "nvcr.io/nvidia/nemo:26.08"


def _sft_cfg(*, pretrained=None, load=None, save="/ckpt/sft") -> SimpleNamespace:
    checkpoint = SimpleNamespace(pretrained_checkpoint=pretrained, load=load, save=save)
    return SimpleNamespace(checkpoint=checkpoint, model="recipe-model")


def _sft_container(**extra: object) -> dict:
    block = {
        "hf_model_path": "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        "trust_remote_code": True,
        "load_hf_weights": True,
        "hf_load": {"inherit_save_as_load": True, "clear_pretrained_checkpoint": True},
        "checkpoint": {"save": "/ckpt/sft"},
    }
    block.update(extra)
    return block


def _install_checkpoint_utils(
    monkeypatch: pytest.MonkeyPatch, *, megatron_dirs: set[str], hf_dirs: set[str] | None
) -> None:
    module = ModuleType("megatron.bridge.training.utils.checkpoint_utils")
    module.checkpoint_exists = lambda path: path in megatron_dirs
    if hf_dirs is not None:
        module.is_hf_checkpoint_dir = lambda path: path in hf_dirs
    monkeypatch.setitem(sys.modules, "megatron.bridge.training.utils.checkpoint_utils", module)


def test_sft_fresh_run_uses_hf_snapshot_not_empty_save_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """MB 0c565c9 finetune() rejects an empty save-as-load path; use the HF snapshot."""
    import huggingface_hub

    from nemotron.steps._runners import megatron_bridge as runner

    _install_checkpoint_utils(monkeypatch, megatron_dirs=set(), hf_dirs={"/hf/snapshots/nano4b"})
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id: "/hf/snapshots/nano4b")

    cfg = _sft_cfg()
    runner._maybe_load_hf_weights(cfg, _sft_container())

    assert cfg.checkpoint.pretrained_checkpoint == "/hf/snapshots/nano4b"
    assert cfg.checkpoint.load is None
    assert cfg.checkpoint.hf_trust_remote_code is True
    assert cfg.model == "recipe-model"


def test_sft_inherit_save_as_load_only_when_save_has_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemotron.steps._runners import megatron_bridge as runner

    _install_checkpoint_utils(monkeypatch, megatron_dirs={"/ckpt/sft"}, hf_dirs=set())

    cfg = _sft_cfg(save="/ckpt/sft")
    runner._maybe_load_hf_weights(cfg, _sft_container())

    assert cfg.checkpoint.load == "/ckpt/sft"
