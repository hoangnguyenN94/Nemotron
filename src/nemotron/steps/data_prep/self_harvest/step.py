#!/usr/bin/env python3
# /// script
# [tool.runspec]
# schema = "1"
# name = "steps/data_prep/self_harvest"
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

"""Self-harvest data prep for ``rl/nemo_rl/anchored_rlvr``.

``mode: import`` turns an existing ON harvest and OFF harvest of the model into ``stage1.jsonl`` and
``stage2.jsonl`` (plus ``summary.json``), with the reference trainer's exact row selection, ``L_off`` and ``g``
(see ``harvest.py``). ``mode: generate`` is an offline-vLLM harvester (needs GPUs: raise ``gpus_per_node``) that
writes ON / OFF harvest run dirs (sharded by id hash, resumable, labelled as in ``labels.py``) and then imports them;
with ``generate.num_shards > 1`` each job harvests its shard only, and import runs separately afterwards.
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
    from nemotron.steps.data_prep.self_harvest.harvest import generate, import_rows, write_jsonl

    out = Path(cfg["output_dir"])
    harvest, off_harvest = cfg.get("harvest"), cfg.get("off_harvest")
    if cfg["mode"] == "generate":
        g = cfg["generate"]
        paths = generate(
            cfg["prompts"],
            out / "harvest",
            model=cfg["model"],
            revision=cfg.get("revision"),
            family=cfg["family"],
            samples=g["samples"],
            off_samples=g.get("off_samples"),
            max_on_tokens=g["max_on_tokens"],
            max_off_tokens=g["max_off_tokens"],
            temperature=g.get("temperature", 1.0),
            top_p=g.get("top_p", 1.0),
            tensor_parallel_size=g["tensor_parallel_size"],
            seed=cfg["seed"],
            min_agreement=(cfg.get("label") or {}).get("min_agreement", 0.75),
            shard=g.get("shard", 0),
            num_shards=g.get("num_shards", 1),
            chunk_size=g.get("chunk_size", 256),
        )
        harvest, off_harvest = paths["on"], paths["off"]
        if g.get("num_shards", 1) > 1:  # the other shards may still be running: import once all have finished
            print(f"shard done; when every shard has finished run mode=import harvest={harvest} "
                  f"off_harvest={off_harvest}", flush=True)  # fmt: skip
            return {"harvest": paths}
    elif cfg["mode"] != "import":
        raise ValueError(f"mode must be import or generate, got {cfg['mode']!r}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))

    def count_tokens(text: str) -> int:
        return len(tok(text, add_special_tokens=False).input_ids)

    summaries = {}
    for stage in cfg["stages"]:
        rows, summary = import_rows(
            harvest, off_harvest, count_tokens, stage=stage, seed=cfg["seed"],
            labels=(cfg.get("labels") or {}).get(f"stage{stage}", "harvest"), **cfg["filters"],
        )  # fmt: skip
        summary["path"] = str(out / f"stage{stage}.jsonl")
        write_jsonl(rows, summary["path"])
        summaries[f"stage{stage}"] = summary
        print(json.dumps(summary), flush=True)
    (out / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


if __name__ == "__main__":
    main()
