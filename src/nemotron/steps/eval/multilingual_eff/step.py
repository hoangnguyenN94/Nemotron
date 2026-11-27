#!/usr/bin/env python3
# /// script
# [tool.runspec]
# schema = "1"
# name = "steps/eval/multilingual_eff"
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

"""Multilingual reasoning-efficiency eval: accuracy and output tokens, thinking ON and OFF, in en / vi / hi.

Runs lm-eval against an endpoint you host, scores the logged samples, judges m-ArenaHard and (optionally) runs
τ-bench 2.0 / SEATau; writes ``summary.json`` and ``summary.md`` to ``output_dir`` (see ``runner.py``).
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from nemotron.kit.train_script import parse_config_and_overrides
from nemotron.steps._runners.nemo_rl import load_nemo_rl_step_config

DEFAULT_CONFIG = Path(__file__).parent / "config" / "default.yaml"
REQUIRED = ("target.url", "target.model_id", "target.tokenizer", "output_dir")


def load_config(config_path: Path, overrides: list[str] | None = None) -> dict:
    cfg = load_nemo_rl_step_config(Path(config_path), overrides or [])
    missing = [k for k in REQUIRED if OmegaConf.select(cfg, k) in (None, "")]
    if missing:
        raise ValueError(f"set {', '.join(missing)} (see config/default.yaml)")
    return OmegaConf.to_container(cfg, resolve=True)


def main() -> None:
    from nemotron.steps.eval.multilingual_eff.runner import run

    config_path, overrides = parse_config_and_overrides(default_config=DEFAULT_CONFIG)
    run(load_config(config_path, overrides))


if __name__ == "__main__":
    main()
