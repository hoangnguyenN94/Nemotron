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

"""env.plugins register() stays in the GRPO process."""

import sys
import types

from nemotron.steps._runners.nemo_rl import exec_or_run_nemo_rl_grpo


def test_grpo_registers_plugins_before_upstream(tmp_path, monkeypatch) -> None:
    order: list[str] = []
    module = types.ModuleType("unit_mr_plugin")
    module.register = lambda: order.append("register")
    monkeypatch.setitem(sys.modules, "unit_mr_plugin", module)

    config = tmp_path / "cfg.yaml"
    config.write_text("env:\n  plugins:\n    - unit_mr_plugin\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["step", "--config", str(config)])
    monkeypatch.setattr(
        "runpy.run_path",
        lambda path, run_name=None: order.append(f"run:{run_name}:{path}"),
    )

    exec_or_run_nemo_rl_grpo(
        default_config=config,
        upstream_script="/opt/nemo-rl/examples/run_grpo.py",
        description="test",
    )

    assert order == ["register", "run:__main__:/opt/nemo-rl/examples/run_grpo.py"]
    assert sys.argv[:2] == ["/opt/nemo-rl/examples/run_grpo.py", "--config"]
