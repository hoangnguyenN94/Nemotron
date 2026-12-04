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

#!/usr/bin/env python3
# /// script
# [tool.runspec]
# schema = "1"
# name = "steps/data_prep/mr_data_synthesize"
#
# [tool.runspec.run]
# launch = "python"
#
# [tool.runspec.resources]
# nodes = 1
# gpus_per_node = 0
# ///

"""Generate, translate, and post-process native-reasoning training rows.

The stage scripts live next to this file. API keys stay in the environment.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    "generate": ROOT / "scripts" / "run_nemotron_rl_blend_vi.py",
    "prepare": ROOT / "scripts" / "filter_nemotron_multilingual_hi.py",
    "translate": ROOT / "scripts" / "run_nemotron_hi_vi_translate.py",
    "postprocess": ROOT / "scripts" / "postprocess_nemotron_hi_vi.py",
}


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGES))
    args, unknown = parser.parse_known_args()
    if args.stage is None:
        import native_reasoning.data.hi_vi  # noqa: F401
        import native_reasoning.data.hi_vi_filter  # noqa: F401
        import native_reasoning.data.translate  # noqa: F401
        print("mr_data_synthesize ready", flush=True)
        return
    script = STAGES[args.stage]
    sys.argv = [str(script), *unknown]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
