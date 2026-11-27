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

"""Write the ``mleff_*`` lm-eval task YAMLs in ``tasks/`` from ``suite.FAMILIES``.

The YAMLs are committed; run this after changing ``suite.py`` (a test checks they are in sync):

    python -m nemotron.steps.eval.multilingual_eff.generate_tasks
"""

from __future__ import annotations

from pathlib import Path

from nemotron.steps.eval.multilingual_eff.suite import CONDITIONS, FAMILIES, LEVELS, Family

TASK_DIR = Path(__file__).parent / "tasks"

# Model-card sampling is passed per run (--gen_kwargs); these are the task defaults.
GEN = """output_type: generate_until
generation_kwargs:
  until: []
  do_sample: true
  temperature: 1.0
  max_gen_toks: 32768
"""
SCORED = """metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
  - metric: parsed
    aggregation: mean
    higher_is_better: true
  - metric: think_closed
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
"""
GENERATED = """metric_list:
  - metric: answered
    aggregation: mean
    higher_is_better: true
  - metric: think_closed
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
"""


def task_yamls(family: Family) -> dict[str, str]:
    out = {}
    for lang in family.langs:
        docs = family.process_docs if isinstance(family.process_docs, str) else family.process_docs[lang]
        for cond in CONDITIONS:
            for level in LEVELS if family.levels else [None]:
                name = f"mleff_{family.name}_{lang}_{level}_{cond}" if level else f"mleff_{family.name}_{lang}_{cond}"
                target = "question_id" if family.metric == "answered" else "gold"
                out[name] = (
                    f"task: {name}\ntag:\n  - mleff_all\n  - mleff_{family.name}_{cond}\n"
                    f"{family.dataset[lang]}test_split: {level or family.split}\n"
                    f"process_docs: !function utils.{docs}\n"
                    f"doc_to_text: !function utils.{family.prompt}_{cond}\ndoc_to_target: {target}\n"
                    f"process_results: !function utils.{family.scorer}\n"
                    + GEN
                    + (GENERATED if family.metric == "answered" else SCORED)
                )
    return out


def all_yamls() -> dict[str, str]:
    out = {}
    for f in FAMILIES:
        out.update(task_yamls(f))
    return out


def main() -> None:
    for old in TASK_DIR.glob("mleff_*.yaml"):
        old.unlink()
    yamls = all_yamls()
    for name, text in yamls.items():
        (TASK_DIR / f"{name}.yaml").write_text(text, encoding="utf-8")
    print(f"wrote {len(yamls)} task files to {TASK_DIR}")


if __name__ == "__main__":
    main()
