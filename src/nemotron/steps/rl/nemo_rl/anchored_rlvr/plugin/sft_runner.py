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

"""v10 Stage 1: supervised fine-tuning (LoRA) on the model's own short, natural thinking traces.

Each row carries the thinking-ON prompt (the agent row's chat + tools) and the selected sample: ``v10_think`` (the
model's own trace, which closed on its own) and ``v10_reply`` (the reply that followed it). The prompt is rendered with
the same ``prompt_ids`` the harvest used, so the target is exactly the continuation the model produced: thinking,
the think close, the reply and the end of turn. Only the target is trained (the assistant message: NeMo-RL's own SFT mask).

Runs NeMo-RL v0.8.0's ``sft.setup`` / ``sft_train`` with Stage 2's policy backend (Automodel EP 8, LoRA, the anchored
policy worker: fused lm_head log-probs, MTP head skipped in training forwards). The adapter is saved in the same
format as the RL stages, so Stage 2 starts from it with ``anchored.init_adapter``.
"""

from __future__ import annotations

import json
import os
import pprint
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from nemotron.steps._runners.nemo_rl import load_nemo_rl_step_config

# keys of the RL config that NeMo-RL's SFT master config does not take
_RL_ONLY = ("grpo", "loss_fn", "env", "anchored", "run")


def target_ids(tok: Any, family: str, think: str, reply: str) -> list[int]:
    """The trained continuation: the trace, the think close, the reply, the end of turn."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.processor import LAYOUTS, special_ids

    _close_id, eot_id = special_ids(tok, family)
    lay = LAYOUTS[family]
    if think is None:  # v23 thinking-OFF row: the OFF prompt already closes thinking, so the target is the reply alone
        return tok(reply, add_special_tokens=False)["input_ids"] + [eot_id]
    ids = tok(think, add_special_tokens=False)["input_ids"]
    ids += tok(lay.think_close, add_special_tokens=False)["input_ids"]
    ids += tok(reply, add_special_tokens=False)["input_ids"]
    return ids + [eot_id]


def make_processor(family: str, per_sample: bool = False, scale: float = 1.0):
    """A NeMo-RL task-data processor: (entry, spec, tokenizer, max_len, idx) -> DatumSpec with a precomputed mask.

    v20 Stage A v2 ``per_sample`` (``anchored.sft_per_sample``): each row's loss multiplier is 1 / (its target length),
    so NeMo-RL's NLL (sum of mask x multiplier x token loss over the same sum of weights) becomes the mean over rows
    of each row's mean token loss. ``scale`` = the rows' mean target length keeps that true (to batch-level noise)
    even where the normaliser counts plain tokens, so the loss keeps its usual size either way. Short rows (a one-sentence thought + a spoken line) then weigh as much as long
    twin / replay rows; with per-token averaging they were ~4% of the loss and the early think-close was not learned."""
    import torch

    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.processor import chat_of, prompt_ids

    def process(entry: dict, _spec: Any, tok: Any, max_len: int, idx: int) -> dict:
        row = entry["row"]
        messages, tools = chat_of(row)
        off = bool(row.get("think_off"))  # v23: thinking-OFF replay rows (OFF render, reply-only target)
        p = list(prompt_ids(tok, messages, thinking=not off, family=family, tools=tools))
        t = target_ids(tok, family, None if off else row["v10_think"], row["v10_reply"])
        mult = float(scale) / max(1, len(t)) if per_sample else 1.0
        if len(p) + len(t) > max_len:  # too long: keep a stub, train nothing (NeMo-RL's own convention)
            p, t, mult = p[:4], t[:4], 0.0
        pt, tt = torch.tensor(p, dtype=torch.long), torch.tensor(t, dtype=torch.long)
        log = [
            {"role": "user", "content": "", "token_ids": pt, "token_loss_mask": torch.zeros_like(pt)},
            {"role": "assistant", "content": "", "token_ids": tt, "token_loss_mask": torch.ones_like(tt)},
        ]
        return {"message_log": log, "length": len(p) + len(t), "extra_env_info": None, "loss_multiplier": mult,
                "idx": idx, "task_name": "v10_sft"}  # fmt: skip

    return process


class _Rows:
    """The jsonl rows as a list (NeMo-RL indexes it; every row keeps its own schema)."""

    def __init__(self, path: str):
        self.data = [{"row": json.loads(line), "task_name": "v10_sft"} for line in open(path) if line.strip()]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> dict:
        return self.data[i]


def run_v10_sft(*, config_path: Path, overrides: list[str] | None = None) -> None:
    if not OmegaConf.has_resolver("mul"):
        OmegaConf.register_new_resolver("mul", lambda a, b: a * b)
    cfg_omega = load_nemo_rl_step_config(Path(config_path), overrides or [])
    config: dict[str, Any] = OmegaConf.to_container(cfg_omega, resolve=True)
    family = (config.get("anchored") or {}).get("family", "nemotron_h")
    init_adapter = (config.get("anchored") or {}).get("init_adapter")  # v11 warm start: from the Stage 1 adapter
    per_sample = bool((config.get("anchored") or {}).get("sft_per_sample", False))  # v20 Stage A v2
    for k in _RL_ONLY:
        config.pop(k, None)
    if init_adapter:
        from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.runner import apply_init_adapter

        apply_init_adapter(config, init_adapter)
        print(f"SFT starts from adapter {init_adapter}")
    config["policy"].pop("generation", None)  # no rollouts in SFT (NotRequired in PolicyConfig)
    data_path = config["data"]["train"]["data_path"]

    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.runner import (
        _maybe_chdir_to_nemo_rl_workdir,
        _patch_wandb,
        use_anchored_worker,
    )

    _maybe_chdir_to_nemo_rl_workdir()
    _patch_wandb(config)

    from nemo_rl.algorithms import sft
    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.data.datasets import AllTaskProcessedDataset
    from nemo_rl.data.interfaces import TaskDataSpec
    from nemo_rl.distributed.virtual_cluster import init_ray
    from nemo_rl.utils.logger import get_next_experiment_dir

    master_config = sft.MasterConfig(**config)
    master_config.logger["log_dir"] = get_next_experiment_dir(master_config.logger["log_dir"])
    init_ray()
    tok = get_tokenizer(master_config.policy["tokenizer"])
    spec = TaskDataSpec(task_name="v10_sft")
    rows = _Rows(data_path)
    max_len = master_config.policy["max_total_sequence_length"]
    scale = 1.0
    if per_sample:  # the rows' mean target length (exact tokens), so the per-row multipliers average 1
        lens = [len(target_ids(tok, family, None if d["row"].get("think_off") else d["row"]["v10_think"], d["row"]["v10_reply"]))
                for d in rows.data]
        scale = sum(lens) / max(1, len(lens))
    dataset = AllTaskProcessedDataset(rows, tok, spec, {"v10_sft": (spec, make_processor(family, per_sample, scale))},
                                      max_seq_length=max_len)
    print(f"v10 SFT loss weighting: {'per row (scale ' + format(scale, '.1f') + ' / target length)' if per_sample else 'per token'}",
          flush=True)  # fmt: skip
    first = dataset[0]
    print(f"v10 SFT: {len(rows)} rows from {data_path}; row 0: prompt {len(first['message_log'][0]['token_ids'])} "
          f"tokens, target {len(first['message_log'][1]['token_ids'])} tokens")  # fmt: skip
    print("row 0 target text:", tok.decode(first["message_log"][1]["token_ids"].tolist())[:600])

    if (master_config.policy.get("automodel_cfg") or {}).get("lora_cfg", {}).get("enabled"):
        use_anchored_worker(master_config.policy)  # fused lm_head log-probs + MTP head skipped in training
    print("Final config:")
    pprint.pprint(master_config)
    (policy, _cluster, train_dl, val_dl, loss_fn, logger, checkpointer, save_state, master_config) = sft.setup(
        master_config, tok, dataset, None
    )
    if os.environ.get("ANCHORED_FUSED_LM_HEAD", "1") != "0":
        loss_fn.use_fused_linear_logprobs = True
        print("training loss: fused lm_head log-probs (no [B, S, V] logits)")
    with checkpointer:
        sft.sft_train(policy, train_dl, val_dl, tok, loss_fn, master_config, logger, checkpointer, save_state)
