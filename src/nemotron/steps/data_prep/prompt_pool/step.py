#!/usr/bin/env python3
# /// script
# [tool.runspec]
# schema = "1"
# name = "steps/data_prep/prompt_pool"
# image = "nvcr.io/nvidia/nemo-rl:v0.6.0"
#
# [tool.runspec.run]
# launch = "python"
#
# [tool.runspec.config]
# dir = "./config"
# default = "default"
# format = "omegaconf"
#
# [tool.runspec.resources]
# nodes = 1
# gpus_per_node = 0
# ///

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

"""Prompt-pool data prep (CPU): configured sources -> deduplicated, decontaminated ``prompts.jsonl``.

Writes ``prompts.jsonl`` (one ``{id, source, domain, messages, reference, meta[, tools]}`` per prompt) and
``summary.json`` (counts per source / domain, dropped duplicates and eval overlaps, rows available per source before
sampling) under ``output_dir``. The pool is the ``prompts`` input of ``data_prep/self_harvest`` generate mode.
"""

from __future__ import annotations

import json
from pathlib import Path

from omegaconf import OmegaConf

from nemotron.kit.train_script import parse_config_and_overrides
from nemotron.steps._runners.nemo_rl import load_nemo_rl_step_config

DEFAULT_CONFIG = Path(__file__).parent / "config" / "default.yaml"


def main() -> None:
    config_path, overrides = parse_config_and_overrides(default_config=DEFAULT_CONFIG)
    cfg = OmegaConf.to_container(load_nemo_rl_step_config(Path(config_path), overrides), resolve=True)
    run(cfg)


def run(cfg: dict) -> dict:
    from nemotron.steps.data_prep.prompt_pool.pool import build_pool, write_pool

    pool, summary = build_pool(cfg)
    paths = write_pool(pool, summary, cfg["output_dir"])
    print(json.dumps({**summary, **paths}, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
