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

"""Prompt sources from NVIDIA's Nemotron RL datasets (NeMo Gym row format).

Each loader records how many rows passed its filters before sampling in ``common.AVAILABLE``.

- ``nv_math``: Nemotron-RL-math-OpenMathReasoning (``question`` / ``expected_answer``) and AceReason-Math
  (``problem`` / ``answer``); short closed-form answers only; the prompt asks for ``\\boxed{}``.
- ``nv_mcqa``: Nemotron-RL-knowledge-mcqa; question and options re-rendered with a ``\\boxed{}`` letter instruction;
  optional pass-rate band from the row's ``reward_profiles``.
- ``nv_if``: Nemotron-RL-instruction_following; IFEval-checkable constraints only (``ifeval:`` reference).
- ``nv_rgym``: Nemotron-RL-ReasoningGym-v1; short exact answers; at most ``per_task`` rows per source task.
- ``nv_code``: Nemotron-RL-coding-competitive_coding; stdin/stdout unit tests as a ``code:`` reference.
- ``toolpivot_grounded``: ``load_toolpivot`` with expected tool calls kept only when every argument value appears in
  the conversation (``grounded``).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from nemotron.steps.data_prep.prompt_pool import common
from nemotron.steps.data_prep.prompt_pool.common import BOXED_SUFFIX, IFEVAL_IDS, IFEVAL_PREFIX, MCQ_BOXED_SUFFIX
from nemotron.steps.data_prep.prompt_pool.sources import grounded, load_toolpivot

NV_MATH = {
    "omr": ("nvidia/Nemotron-RL-math-OpenMathReasoning", "question", "expected_answer", "train"),
    "acereason": ("nvidia/AceReason-Math", "problem", "answer", ""),
}
NV_MCQA = "nvidia/Nemotron-RL-knowledge-mcqa"
NV_IF = "nvidia/Nemotron-RL-instruction_following"
NV_RGYM = "nvidia/Nemotron-RL-ReasoningGym-v1"
NV_CODE = "nvidia/Nemotron-RL-coding-competitive_coding"


def _user_text(r: dict[str, Any]) -> str:
    params = r.get("responses_create_params") or {}
    if isinstance(params, str):
        params = json.loads(params)
    msgs = params.get("input") or []
    return next(
        (m["content"] for m in reversed(msgs) if m.get("role") == "user" and isinstance(m.get("content"), str)), ""
    )


def _short_answer(a: Any, max_chars: int) -> str | None:
    a = str(a or "").strip()
    if not a or len(a) > max_chars or re.search(r"[a-z]{4,}\s+[a-z]{4,}\s+[a-z]{4,}", a):  # no prose answers
        return None
    return a


def load_nv_math(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Per file (``files: {omr: {...}, acereason: {...}}``): ``count``, ``max_answer_chars`` (40), ``max_chars`` (4000)
    on the question, ``revision``, ``include`` (path filter); duplicate questions dropped."""
    out = []
    for name, spec in cfg["files"].items():
        repo, qk, ak, inc = NV_MATH[name]
        keep, seen = [], set()
        for i, r in enumerate(common._repo_rows(repo, spec.get("revision"), spec.get("include", inc))):
            q, a = str(r.get(qk) or "").strip(), _short_answer(r.get(ak), spec.get("max_answer_chars", 40))
            if not q or a is None or len(q) > spec.get("max_chars", 4000) or q in seen:
                continue
            seen.add(q)
            keep.append((i, q, a))
        common.AVAILABLE[f"nv_math:{name}"] += len(keep)
        for i, q, a in common._sample(keep, spec["count"], seed, f"nv_math:{name}"):
            out.append(common._record(f"nv_math_{name}", i, f"math/{name}", q + BOXED_SUFFIX, a))
    return out


def load_nv_mcqa(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """``count`` questions with at least four options; ``pass_rate`` [lo, hi] on the row's first reward profile."""
    lo, hi = cfg.get("pass_rate", [0.0, 1.0])
    keep = []
    for i, r in enumerate(common.iter_repo_rows(NV_MCQA, cfg.get("revision"), "train")):
        opts = r.get("options") or []
        opts = opts[0] if isinstance(opts, list) and len(opts) == 1 and isinstance(opts[0], dict) else opts
        if isinstance(opts, list):
            # one dict per option, every other letter None (parquet struct): keep the non-empty values only
            opts = {k: v for o in opts if isinstance(o, dict) for k, v in o.items() if v}
        opts = {k: v for k, v in (opts or {}).items() if v}
        ans = str(r.get("expected_answer") or "").strip()
        if ans not in opts or len(opts) < 4:
            continue
        rates = [p.get("pass_rate") for p in (r.get("reward_profiles") or []) if isinstance(p, dict)]
        rate = rates[0] if rates else None
        if rate is not None and not lo <= rate <= hi:
            continue
        text = _user_text(r)
        q = re.split(r"\n\s*(?:\(?A[\).:]|A\))\s", text, maxsplit=1)[0]
        q = re.sub(r"(?is)^answer the following multiple choice question\..*?\n\n", "", q).strip()
        if not q or len(q) > cfg.get("max_chars", 4000):
            continue
        keep.append((i, q, opts, ans, rate))
    common.AVAILABLE["nv_mcqa"] += len(keep)
    out = []
    for i, q, opts, ans, rate in common._sample(keep, cfg["count"], seed, "nv_mcqa"):
        body = q + "\n\n" + "\n".join(f"{k}. {v}" for k, v in sorted(opts.items()))
        rec = common._record("nv_mcqa", i, "stem/mcqa", body + MCQ_BOXED_SUFFIX, ans, pass_rate=rate)
        rec["decon_text"] = q
        out.append(rec)
    return out


def load_nv_if(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """``count`` English prompts with at most ``max_constraints`` IFEval-checkable constraints."""
    keep = []
    for r in common._repo_rows(NV_IF, cfg.get("revision")):
        ids, kwargs, text = (
            r.get("instruction_id_list") or [],
            r.get("kwargs") or [],
            str(r.get("prompt") or "").strip(),
        )
        if isinstance(kwargs, str):
            kwargs = json.loads(kwargs)
        if (
            not ids
            or len(ids) > cfg.get("max_constraints", 5)
            or not set(ids) <= IFEVAL_IDS
            or len(kwargs) != len(ids)
            or not text
            or common._ascii_share(text) < 0.98
        ):
            continue
        keep.append(
            (r.get("id"), text, ids, [{k: v for k, v in (kw or {}).items() if v is not None} for kw in kwargs])
        )
    common.AVAILABLE["nv_if"] += len(keep)
    out = []
    for key, text, ids, kwargs in common._sample(keep, cfg["count"], seed, "nv_if"):
        doc = {"key": key, "prompt": text, "instruction_id_list": ids, "kwargs": kwargs}
        out.append(common._record("nv_if", key, f"if/{len(ids)}", text, IFEVAL_PREFIX + json.dumps(doc)))
    return out


def load_nv_rgym(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """``count`` rows from at most ``per_task`` (100) per source task; ``exclude_tasks``; ``max_answer_chars`` (60)."""
    by_task: dict[str, list] = defaultdict(list)
    for i, r in enumerate(common._repo_rows(NV_RGYM, cfg.get("revision"))):
        meta = r.get("metadata") or {}
        meta = json.loads(meta) if isinstance(meta, str) else meta
        task = str(meta.get("source_dataset") or "?")
        if task in set(cfg.get("exclude_tasks", [])):
            continue
        q, a = (
            str(r.get("question") or _user_text(r)).strip(),
            _short_answer(r.get("answer"), cfg.get("max_answer_chars", 60)),
        )
        if not q or a is None or len(q) > cfg.get("max_chars", 6000):
            continue
        by_task[task].append((i, task, q, a))
    common.AVAILABLE["nv_rgym"] += sum(len(v) for v in by_task.values())
    common.AVAILABLE["nv_rgym:tasks"] += len(by_task)
    cap = cfg.get("per_task", 100)
    pool = [x for t in sorted(by_task) for x in common._sample(by_task[t], cap, seed, f"nv_rgym:{t}")]
    out = []
    for i, task, q, a in common._sample(pool, cfg["count"], seed, "nv_rgym"):
        out.append(common._record("nv_rgym", i, f"logic/{task}", q + BOXED_SUFFIX, a))
    return out


def load_nv_code(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """``count`` problems with at least ``min_tests`` (3) stdin/stdout tests."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.codeexec import CODE_PREFIX

    keep = []
    # the repo's data/ parquet files are the RL rows (it also ships an unrelated multi-GB jsonl); streamed
    for r in common.iter_repo_rows(NV_CODE, cfg.get("revision"), cfg.get("include", "data/")):
        vm = r.get("verifier_metadata") or {}
        vm = json.loads(vm) if isinstance(vm, str) else vm
        ut = vm.get("unit_tests") or {}
        ins, outs = ut.get("inputs") or [], ut.get("outputs") or []
        if (
            len(ins) < cfg.get("min_tests", 3)
            or len(ins) != len(outs)
            or not all(isinstance(x, str) for x in ins + outs)
        ):
            continue
        text = _user_text(r)
        if not text or len(text) > cfg.get("max_chars", 8000):
            continue
        if sum(len(x) for x in ins + outs) > cfg.get("max_test_chars", 200000):  # bounds the reference size
            continue
        keep.append((r.get("hash_id"), text, ins, outs, r.get("source")))
    common.AVAILABLE["nv_code"] += len(keep)
    out = []
    for key, text, ins, outs, src in common._sample(keep, cfg["count"], seed, "nv_code"):
        ref = CODE_PREFIX + json.dumps({"kind": "stdio", "inputs": ins, "outputs": outs})
        out.append(common._record("nv_code", key, f"code/{src or 'cc'}", text, ref))
    return out


def load_toolpivot_grounded(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """``load_toolpivot`` over an ``oversample`` (4) times larger sample, then expected calls kept only if grounded;
    ``count`` per file."""
    target = {n: s["count"] for n, s in cfg["files"].items()}
    wide = {"files": {n: {**s, "count": s["count"] * cfg.get("oversample", 4)} for n, s in cfg["files"].items()}}
    recs = load_toolpivot(wide, seed)
    out: list[dict[str, Any]] = []
    for name in target:
        mine = [r for r in recs if r["domain"] == f"tool/{name}"]
        ok = []
        for r in mine:
            exp = json.loads(r["reference"][len("toolcall:") :])
            calls = [e for e in (exp if isinstance(exp, list) else [exp]) if e.get("type") == "function_call"]
            context = json.dumps(r["messages"])
            if all(grounded({"function": {"arguments": c.get("arguments")}}, context) for c in calls):
                ok.append(r)
        common.AVAILABLE[f"toolpivot_grounded:{name}:candidates"] += len(mine)
        common.AVAILABLE[f"toolpivot_grounded:{name}:grounded"] += len(ok)
        out += common._sample(ok, target[name], seed, f"toolpivot_grounded:{name}")
    return out
