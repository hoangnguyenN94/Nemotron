#!/usr/bin/env python3
# /// script
# [tool.runspec]
# schema = "1"
# name = "steps/rl/nemo_rl/anchored_rlvr"
# image = "nvcr.io/nvidia/nemo-rl:v0.8.0"
#
# [tool.runspec.run]
# launch = "ray"
# workdir = "/opt/nemo-rl"
#
# [tool.runspec.config]
# dir = "./config"
# default = "n35_stage2"
# format = "omegaconf"
#
# [tool.runspec.resources]
# nodes = 2
# gpus_per_node = 8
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

"""NeMo-RL anchored RLVR step: GRPO with a length reward anchored on the model's own non-thinking answers.

Runs one stage of the recipe in-process on an unmodified NeMo-RL v0.8.0 install (``plugin/runner.py``).
"""

from __future__ import annotations

from pathlib import Path

from nemotron.steps._runners.nemo_rl import parse_nemo_rl_args

DEFAULT_CONFIG = Path(__file__).parent / "config" / "n35_stage2.yaml"


def main() -> None:
    args, overrides = parse_nemo_rl_args(default_config=DEFAULT_CONFIG, description="NeMo-RL anchored RLVR step")
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.runner import run_anchored_grpo

    run_anchored_grpo(config_path=Path(args.config), overrides=overrides)


if __name__ == "__main__":
    main()
