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

"""Build a deduplicated, decontaminated prompt pool from the configured sources.

Every prompt is checked against the eval sets (GSM8K test, MATH-500, GPQA-Diamond, IFEval; optionally LiveCodeBench
and agent-benchmark task files) by normalized exact match (short items) and shared word n-grams. Sources may give a
``decon_text`` (e.g. instruction-following prompts without their constraint sentences, whose templates IFEval shares
by design) and a ``dedup_text`` (e.g. a whole tool-use conversation).

The pool is shuffled once with ``random.Random(seed)``: the same config and seed give the same ids in the same order.
"""

from __future__ import annotations

import glob
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from nemotron.steps.data_prep.prompt_pool import common, nv_sources, sources

GSM8K = "openai/gsm8k"
MATH500 = "HuggingFaceH4/MATH-500"
GURU = "IFM/guru-RL-92k"
IFEVAL = "google/IFEval"
LCB = "livecodebench/code_generation_lite"

Loader = Callable[[dict[str, Any], int], list[dict[str, Any]]]

LOADERS: dict[str, Loader] = {
    "gsm8k": sources.load_gsm8k,
    "guru": sources.load_guru,
    "webinstruct": sources.load_webinstruct,
    "ifmulti": sources.load_ifmulti,
    "toolpivot": sources.load_toolpivot,
    "areal_tau2": sources.load_areal_tau2,
    "when2call": sources.load_when2call,
    "nemotron_agentic": sources.load_nemotron_agentic,
    "nv_math": nv_sources.load_nv_math,
    "nv_mcqa": nv_sources.load_nv_mcqa,
    "nv_if": nv_sources.load_nv_if,
    "nv_rgym": nv_sources.load_nv_rgym,
    "nv_code": nv_sources.load_nv_code,
    "toolpivot_grounded": nv_sources.load_toolpivot_grounded,
}


# ---------------------------------------------------------------------------
# decontamination
# ---------------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


class Decontaminator:
    """Flags prompts sharing a word n-gram (or, for short items, all words) with any eval item.

    N-grams found in ``boilerplate_df`` or more eval items are instruction templates ("put your final answer within
    boxed"), not question content, and are ignored.
    """

    def __init__(self, eval_texts: Iterable[str], n: int = 13, boilerplate_df: int = 3):
        self.n = n
        df: Counter[tuple[str, ...]] = Counter()
        self.short: set[str] = set()
        for text in eval_texts:
            words = _words(text)
            if len(words) >= n:
                df.update(_ngrams(words, n))
            elif words:
                self.short.add(" ".join(words))
        self.grams = {g for g, count in df.items() if count < boilerplate_df}

    def contaminated(self, text: str) -> bool:
        words = _words(text)
        if " ".join(words) in self.short:
            return True
        return not self.grams.isdisjoint(_ngrams(words, self.n))


def _strings(x: Any, min_chars: int = 60) -> list[str]:
    if isinstance(x, str):
        return [x] if len(x) >= min_chars else []
    if isinstance(x, dict):
        return [s for v in x.values() for s in _strings(v, min_chars)]
    if isinstance(x, list):
        return [s for v in x for s in _strings(v, min_chars)]
    return []


def eval_texts(cfg: dict[str, Any]) -> list[str]:
    """Questions of every benchmark reported on: GSM8K test, MATH-500, GPQA-Diamond (Guru's ungated offline copy),
    IFEval, LiveCodeBench v5/v6 (``lcb_revision``) and every string of 60+ characters in the files matching
    ``bench_files`` globs (agent-benchmark tasks)."""
    texts = [
        r["question"] for r in common._read_parquet(common._download(GSM8K, "main/test-00000-of-00001.parquet", None))
    ]
    texts += [r["problem"] for r in common._read_jsonl(common._download(MATH500, "test.jsonl", None))]
    gpqa = common._read_parquet(
        common._download(GURU, "offline_eval/stem__gpqa_diamond_198.parquet", cfg.get("guru_revision"))
    )
    texts += [m["content"] for r in gpqa for m in r["prompt"] if m["role"] == "user"]
    texts += [
        r["prompt"]
        for r in common._read_jsonl(common._download(IFEVAL, "ifeval_input_data.jsonl", cfg.get("ifeval_revision")))
    ]
    if cfg.get("lcb_revision"):
        for name in ("test5.jsonl", "test6.jsonl"):
            texts += [
                r["question_content"] for r in common._read_jsonl(common._download(LCB, name, cfg["lcb_revision"]))
            ]
    for pattern in [p for p in cfg.get("bench_files") or [] if p]:  # unset env placeholders resolve to null
        for p in sorted(glob.glob(pattern, recursive=True)):
            texts += _strings(json.loads(Path(p).read_text()))
    return texts


# ---------------------------------------------------------------------------
# pool
# ---------------------------------------------------------------------------


def build_pool(cfg: dict[str, Any], texts: Iterable[str] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load every configured source in config order, drop eval overlaps and duplicates, and shuffle.

    ``texts`` replaces ``eval_texts(cfg["decontamination"])`` (tests, or a cached eval set)."""
    seed = cfg.get("seed", 0)
    decon_cfg = cfg.get("decontamination") or {}
    decon = Decontaminator(eval_texts(decon_cfg) if texts is None else texts, n=decon_cfg.get("ngram", 13))
    common.AVAILABLE.clear()
    pool, seen = [], set()
    dropped: Counter[str] = Counter()
    for source, source_cfg in cfg["sources"].items():
        if source not in LOADERS:
            raise ValueError(f"unknown prompt source {source!r}; known: {sorted(LOADERS)}")
        for rec in LOADERS[source](source_cfg, seed):
            text = rec.pop("dedup_text", None) or rec["messages"][-1]["content"]
            digest = hashlib.sha1(" ".join(_words(text)).encode()).hexdigest()
            if digest in seen:
                dropped[f"{rec['domain']}:duplicate"] += 1
                rec.pop("decon_text", None)
            elif decon.contaminated(rec.pop("decon_text", text)):
                dropped[f"{rec['domain']}:eval_overlap"] += 1
            else:
                seen.add(digest)
                pool.append(rec)
    random.Random(seed).shuffle(pool)  # mixes domains so every shard sees the same blend
    summary = {
        "total": len(pool),
        "by_source": dict(sorted(Counter(r["source"] for r in pool).items())),
        "by_domain": dict(sorted(Counter(r["domain"] for r in pool).items())),
        "dropped": dict(sorted(dropped.items())),
        "available": dict(sorted(common.AVAILABLE.items())),
    }
    return pool, summary


def write_pool(pool: Iterable[dict[str, Any]], summary: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """``prompts.jsonl`` (written to a temp file, then renamed) and ``summary.json`` under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prompts.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        for rec in pool:
            f.write(json.dumps(rec) + "\n")
    tmp.replace(path)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return {"prompts": str(path), "summary": str(out / "summary.json")}
