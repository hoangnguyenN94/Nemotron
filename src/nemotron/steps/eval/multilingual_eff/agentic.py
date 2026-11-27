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

"""Agent tasks: τ-bench 2.0 (text, en / hi) and SEATau (vi), pass^1 and agent tokens per task.

Both benchmarks are checked out at pinned commits and run with their own ``tau2 run`` CLI. The agent is the model
under test on an OpenAI-compatible chat endpoint that serves tool calls and reasoning (vLLM with a tool-call parser
and a reasoning parser); thinking ON / OFF goes through ``chat_template_kwargs.enable_thinking``. The user simulator,
the NL-assertion and communication judges and the environment interface share one OpenAI-compatible endpoint
(``agentic.user_llm``), patched into the checkout's ``tau2/config.py`` in place of the default hosted models.

  τ-bench 2.0:  airline / retail / telecom, 50 frozen tasks each, ``--language en|hi``
  SEATau (vi):  the same domains in two scenarios, l2_interaction (user and agent in Vietnamese) and l2_domain
                (tools, policy, database and tasks in Vietnamese too)

pass^1 = mean task reward over every simulation of the benchmark (all domains; for SEATau both scenarios). A
simulation that ended in an error counts as unsolved; ``acc_clean`` drops those, and ``n_errored`` says how many.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

REPOS = {  # benchmark family -> (git url, pinned commit, uv sync extras)
    "tau2": ("https://github.com/sierra-research/tau2-bench", "033bf082f48e4a3c6a1256208e93cf2ce9c3bb6f", []),
    "seatau": (
        "https://github.com/SEACrowd/SEATauBench",
        "312f3e6eb87c94ad2554a74cc4f4b96baa6f89f9",
        ["--extra", "experiments"],
    ),
}
DOMAINS = ("airline", "retail", "telecom")
# tau2's hosted defaults replaced by the configured user / judge model
PATCHED = ("LLM_NL_ASSERTIONS", "LLM_ENV_INTERFACE", "SEMANTIC_COMMUNICATE_MODEL")
SEATAU_SCENARIOS = {
    "l2_interaction": ["user_system", "agent_system", "greeting"],
    "l2_domain": ["user_system", "agent_system", "greeting", "tools", "policy", "db", "tasks"],
}


def checkout(family: str, workdir: Path) -> Path:
    url, sha, extras = REPOS[family]
    src = workdir / f"{family}-{sha[:8]}"
    if not (src / ".synced").exists():
        subprocess.run(["rm", "-rf", str(src)], check=True)
        subprocess.run(["git", "clone", "-q", url, str(src)], check=True)
        subprocess.run(["git", "-C", str(src), "checkout", "-q", sha], check=True)
        subprocess.run(["uv", "sync", "-q", *extras], cwd=src, check=True)
        (src / ".synced").touch()
    return src


def patch_config(src: Path, model: str, args: dict) -> None:
    """Point tau2's judges and environment interface at ``model`` (idempotent)."""
    p = src / "src" / "tau2" / "config.py"
    s = p.read_text(encoding="utf-8")
    for k in PATCHED:
        s = re.sub(rf"^DEFAULT_{k} = .*$", f'DEFAULT_{k} = "{model}"', s, flags=re.M)
        s = re.sub(rf"^DEFAULT_{k}_ARGS = .*$", f"DEFAULT_{k}_ARGS = {json.dumps(args)}", s, flags=re.M)
    p.write_text(s, encoding="utf-8")


def commands(bench: str, cond: str, cfg: dict, out: Path) -> list[list[str]]:
    """``tau2 run`` command lines for one benchmark and thinking condition (results under ``out``)."""
    a, u = cfg["agent"], cfg["user_llm"]
    agent_args = {
        "api_base": a["url"],
        **a.get("sampling", {}),
        "extra_body": {"chat_template_kwargs": {"enable_thinking": cond == "think"}},
    }
    user_args = {"api_base": u["url"], **u.get("args", {})}
    common = [
        "--agent-llm",
        f"hosted_vllm/{a['model_id']}",
        "--agent-llm-args",
        json.dumps(agent_args),
        "--user-llm",
        f"hosted_vllm/{u['model_id']}",
        "--user-llm-args",
        json.dumps(user_args),
        "--max-concurrency",
        str(cfg.get("concurrency", 16)),
    ]
    if cfg.get("num_tasks"):
        common += ["--num-tasks", str(cfg["num_tasks"])]
    cmds = []
    for dom in DOMAINS:
        if bench.startswith("tau-"):
            cmds.append(
                [
                    "uv",
                    "run",
                    "tau2",
                    "run",
                    "--benchmark",
                    "text",
                    "--language",
                    bench.split("-")[1],
                    "--domain",
                    dom,
                    *common,
                    "--save-to",
                    str(out / dom),
                ]
            )
        else:
            for scen, parts in SEATAU_SCENARIOS.items():
                cmds.append(
                    [
                        "uv",
                        "run",
                        "tau2",
                        "run",
                        "--domain",
                        dom,
                        "--seatau-scenario",
                        scen,
                        "--lang-id",
                        "vi",
                        "--lang-components",
                        *parts,
                        *common,
                        "--save-to",
                        str(out / f"{scen}-{dom}"),
                    ]
                )
    return cmds


def run(cfg: dict, conditions: list[str], out_dir: Path, dry_run: bool = False) -> dict:
    """Run every configured benchmark x condition; returns ``summarize(out_dir)``."""
    workdir = Path(cfg.get("workdir") or out_dir / "_src")
    env = {**os.environ, "HOSTED_VLLM_API_KEY": os.environ.get(cfg.get("api_key_env") or "", "") or "none"}
    for bench in cfg["benchmarks"]:
        family = "tau2" if bench.startswith("tau-") else "seatau"
        res = out_dir / bench
        cmds = {cond: commands(bench, cond, cfg, res / cond) for cond in conditions}
        if dry_run:
            for cond, cs in cmds.items():
                for c in cs:
                    print("DRY-RUN", bench, cond, " ".join(c))
            continue
        workdir.mkdir(parents=True, exist_ok=True)
        src = checkout(family, workdir)
        u = cfg["user_llm"]
        patch_config(src, f"hosted_vllm/{u['model_id']}", {"api_base": u["url"], **u.get("args", {})})
        for cond, cs in cmds.items():
            for c in cs:
                subprocess.run(c, cwd=src, env=env, check=False)  # a failed domain still leaves the others' results
    return summarize(out_dir)


def agent_tokens(sim: dict) -> int:
    u = sim.get("agent_usage")
    if isinstance(u, dict) and u.get("completion_tokens") is not None:
        return u["completion_tokens"]
    return sum(
        (m.get("usage") or {}).get("completion_tokens") or 0
        for m in sim.get("messages") or []
        if m.get("role") == "assistant"
    )


def summarize(out_dir: Path) -> dict:
    """``{bench: {cond: {acc, acc_clean, out_tok, n, n_errored, terminations, per_part}}}`` from results.json files."""
    rows = defaultdict(list)
    for p in sorted(Path(out_dir).glob("*/*/*/**/results.json")):
        bench, cond, part = p.relative_to(out_dir).parts[:3]
        for s in json.loads(p.read_text(encoding="utf-8")).get("simulations") or []:
            r = float((s.get("reward_info") or {}).get("reward") or 0.0)
            term = str(s.get("termination_reason") or "none").split(".")[-1].lower()
            rows[(bench, cond)].append((r, agent_tokens(s), part, term))
    out = defaultdict(dict)
    for (bench, cond), rs in sorted(rows.items()):
        parts, terms = defaultdict(list), defaultdict(int)
        for r, _, part, term in rs:
            parts[part].append(r)
            terms[term] += 1
        clean = [r for r, _, _, term in rs if "error" not in term]  # cut short by errors: says nothing about the model
        out[bench][cond] = {
            "acc": 100 * sum(r for r, *_ in rs) / len(rs),
            "out_tok": sum(t for _, t, *_ in rs) / len(rs),
            "n": len(rs),
            "n_errored": len(rs) - len(clean),
            "acc_clean": 100 * sum(clean) / len(clean) if clean else None,
            "terminations": dict(terms),
            "per_part": {q: 100 * sum(v) / len(v) for q, v in sorted(parts.items())},
        }
    return dict(out)
