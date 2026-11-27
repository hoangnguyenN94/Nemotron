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

"""Run the suite against one served model and write ``summary.json`` / ``summary.md``.

1. lm-eval, one family at a time, against ``<endpoint>/v1/completions`` (prompts pre-rendered with the model's chat
   template, ``tasks/utils.py``), with ``--log_samples``.
2. ``scoring.py`` on the logged samples: accuracy, output tokens, answer language.
3. m-ArenaHard: thinking-OFF answers judged against thinking-ON answers (``arena_judge.py``).
4. Agent tasks (``agentic.py``), if enabled.
5. One table, rows Language -> Benchmark, columns thinking OFF / ON, each cell ``accuracy (mean output tokens)``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from nemotron.steps.eval.multilingual_eff import agentic, arena_judge, scoring
from nemotron.steps.eval.multilingual_eff.suite import AGENTIC, BY_NAME, FAMILIES, LANGUAGES, LEVELS, task_names

TASK_DIR = Path(__file__).parent / "tasks"


def lm_eval_command(cfg: dict, family: str, out: Path) -> list[str]:
    fam = BY_NAME[family]
    tasks = [
        t
        for lang in fam.langs
        if lang in cfg["languages"]
        for c in cfg["conditions"]
        for t in task_names(fam, lang, c)
    ]
    t, ep = cfg["target"], cfg["generation"]
    model_args = (
        f"model={t['model_id']},base_url={t['url'].rstrip('/')}/v1/completions,tokenizer_backend=none,"
        f"num_concurrent={cfg['concurrency']},max_retries=5,timeout=7200,tokenized_requests=False"
    )
    gen = ",".join(f"{k}={v}" for k, v in ep.items())
    gen += ",skip_special_tokens=False,add_special_tokens=False"  # keep the end-of-thinking marker; no second BOS
    cmd = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "local-completions",
        "--model_args",
        model_args,
        "--include_path",
        str(TASK_DIR),
        "--tasks",
        ",".join(tasks),
        "--gen_kwargs",
        gen,
        "--log_samples",
        "--output_path",
        str(out / family),
        "--use_cache",
        str(out / f"cache_{family}"),
    ]
    if cfg.get("limit"):
        cmd += ["--limit", str(cfg["limit"])]
    return cmd


def _row(family_name: str, lang: str, cond: str, scores: dict) -> dict | None:
    """One family x language x condition from the per-task scores (PolyMath levels weighted 1/2/4/8)."""
    fam = BY_NAME[family_name]
    names = task_names(fam, lang, cond)
    if not all(n in scores for n in names):
        return None
    if not fam.levels:
        return scores[names[0]]
    w = dict(zip(names, LEVELS.values()))
    tot = sum(w.values())
    return {
        "acc": sum(scores[n]["acc"] * w[n] for n in names) / tot,
        "out_tok": sum(scores[n]["out_tok"] * scores[n]["n"] for n in names) / sum(scores[n]["n"] for n in names),
        "n": sum(scores[n]["n"] for n in names),
    }


def table(scores: dict, arena: dict, tau: dict) -> dict:
    """``{lang: {benchmark: {cond: {acc, out_tok}}}}``; accuracy in %, m-ArenaHard OFF as win % vs ON."""
    out = {lang: {} for lang in LANGUAGES}
    for fam in FAMILIES:
        for lang in fam.langs:
            cells = {}
            for cond in ("nothink", "think"):
                r = _row(fam.name, lang, cond, scores)
                if r is None:
                    continue
                if fam.name == "arenahard":
                    win = (arena.get(lang) or {}).get("win_rate") if cond == "nothink" else None
                    cells[cond] = {"acc": win, "out_tok": r["out_tok"], "reference": cond == "think"}
                else:
                    cells[cond] = {"acc": 100 * r["acc"], "out_tok": r["out_tok"]}
            if cells:
                out[lang][fam.label] = cells
    for bench, conds in tau.items():
        lang, label = AGENTIC[bench]
        out[lang][label] = {
            c: {"acc": v["acc"], "out_tok": v["out_tok"], "n": v["n"], "n_errored": v["n_errored"]}
            for c, v in conds.items()
        }
    return out


def markdown(tab: dict, model: str) -> str:
    def cell(c):
        if c is None:
            return "–"
        tok = f"{c['out_tok']:,.0f}" if c.get("out_tok") is not None else "–"
        if c.get("reference"):
            return f"ref ({tok})"
        acc = "–" if c.get("acc") is None else f"{c['acc']:.1f}"
        flag = "†" if c.get("n_errored") and 10 * c["n_errored"] >= c["n"] else ""  # >= 10% of simulations errored
        return f"{acc}{flag} ({tok})"

    lines = [f"| Language | Benchmark | {model} Off | {model} On |", "|---|---|---|---|"]
    for lang, rows in tab.items():
        for bench, cells in rows.items():
            lines.append(f"| {lang} | {bench} | {cell(cells.get('nothink'))} | {cell(cells.get('think'))} |")
    return "\n".join(lines) + "\n"


def run(cfg: dict) -> dict:
    out = Path(cfg["output_dir"])
    t = cfg["target"]
    os.environ["MLEFF_TOKENIZER"] = t["tokenizer"] + (f"@{t['revision']}" if t.get("revision") else "")
    if t.get("api_key_env"):
        os.environ["OPENAI_API_KEY"] = os.environ.get(t["api_key_env"], "")
    families = [f for f in cfg["families"] if f in BY_NAME]
    unknown = set(cfg["families"]) - set(BY_NAME) - {"agentic"}
    if unknown:
        raise ValueError(f"unknown families {sorted(unknown)}; choose from {sorted(BY_NAME)} or agentic")

    for fam in families:
        cmd = lm_eval_command(cfg, fam, out)
        print(("DRY-RUN " if cfg["dry_run"] else "") + " ".join(cmd), flush=True)
        if not cfg["dry_run"]:
            subprocess.run(cmd, check=True)

    tau = {}
    if "agentic" in cfg["families"]:
        tau = agentic.run(cfg["agentic"], list(cfg["conditions"]), out / "agentic", dry_run=cfg["dry_run"])
    if cfg["dry_run"]:
        return {}

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(t["tokenizer"], revision=t.get("revision"), trust_remote_code=True)
    lid = cfg["scoring"].get("lid_model")
    scores = scoring.score_dir(
        out,
        lambda s: len(tok(s, add_special_tokens=False).input_ids),
        scoring.fasttext_predictor(lid) if lid else None,
    )
    arena = {}
    if "arenahard" in families and set(cfg["conditions"]) >= {"think", "nothink"} and cfg["judge"].get("enabled"):
        arena = arena_judge.judge(
            out / "arenahard", [lang for lang in cfg["languages"] if lang in LANGUAGES], cfg["judge"]
        )

    tab = table(scores, arena, tau)
    summary = {
        "model": t["model_id"],
        "tokenizer": t["tokenizer"],
        "revision": t.get("revision"),
        "table": tab,
        "tasks": scores,
        "arenahard": arena,
        "agentic": tau,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    md = markdown(tab, cfg.get("label") or t["model_id"])
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return summary
