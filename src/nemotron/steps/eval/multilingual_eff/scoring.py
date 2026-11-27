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

"""Cost and answer language per task, from lm-eval ``--log_samples`` output of the ``mleff_*`` tasks.

Per task: ``acc`` / ``parsed`` / ``think_closed`` (from the task scorer), ``out_tok`` (mean generated tokens, model
tokenizer, thinking included), ``think_tok`` (of which thinking), ``out_p95`` and, when a fastText LID model is given,
``ans_lang`` (share of answers whose text is mostly in the prompt language). thinking-OFF samples have no thinking
block: the whole generation is the answer.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from nemotron.steps.eval.multilingual_eff.tasks.utils import split_thinking

SAMPLES = re.compile(r"samples_(mleff_.+?)_\d{4}-\d{2}-\d{2}T")
# masked before language ID: code, maths, numbers and punctuation say nothing about the language
MASKS = [
    re.compile(r"```.*?```", re.S),
    re.compile(r"\$\$.*?\$\$", re.S),
    re.compile(r"\\\[.*?\\\]", re.S),
    re.compile(r"\\\(.*?\\\)", re.S),
    re.compile(r"\$[^$\n]*\$"),
    re.compile(r"\\[A-Za-z]+(\{[^}]*\})?"),
    re.compile(r"[0-9०-९.,:;=+\-*/^×÷%<>()\[\]{}|_\\]+"),
]
SPLIT = re.compile(r"(?<=[.!?।॥])\s+|\n+|[\"“”„«»]")
MIN_LETTERS = 12


def segments(text: str):
    """Sentences of ``text`` with code, maths and numbers masked out; short fragments are dropped."""
    for m in MASKS[:-1]:  # block-level masks first: they may span sentence ends
        text = m.sub(" ", text)
    for s in SPLIT.split(text):  # split before masking punctuation, which removes the sentence ends
        s = " ".join(MASKS[-1].sub(" ", s).split())
        if sum(ch.isalpha() for ch in s) >= MIN_LETTERS:
            yield s


def lang_share(text: str, lang: str, predict: Callable[[str], str]) -> float | None:
    """Character-weighted share of ``text``'s sentences that ``predict`` labels ``lang``; None if no text."""
    tot = hit = 0
    for s in segments(text):
        tot += len(s)
        hit += len(s) if predict(s) == lang else 0
    return hit / tot if tot else None


def fasttext_predictor(model_path: str) -> Callable[[str], str]:
    import fasttext

    model = fasttext.load_model(model_path)
    return lambda s: model.predict(s, k=1)[0][0].removeprefix("__label__")


def score_samples(path: Path, count_tokens: Callable[[str], int], nothink: bool, predict=None) -> list[dict]:
    rows = []
    for line in path.open(encoding="utf-8"):
        s = json.loads(line)
        raw = s["resps"][0][0]
        think, ans, closed = split_thinking(raw)
        if nothink:
            think, closed = "", True
        elif not closed:
            think = raw
        row = {
            "doc_id": s["doc_id"],
            "lang": s["doc"].get("lang", "en"),
            "acc": s.get("acc"),
            "parsed": s.get("parsed"),
            "think_closed": float(closed),
            "out_tok": count_tokens(raw),
            "think_tok": count_tokens(think) if think else 0,
        }
        if predict is not None:
            row["ans_lang"] = lang_share(ans, row["lang"], predict)
        rows.append(row)
    return rows


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for k in ("acc", "parsed", "think_closed", "out_tok", "think_tok"):
        out[k] = _mean(r[k] for r in rows)
    out["out_p95"] = sorted(r["out_tok"] for r in rows)[int(0.95 * (len(rows) - 1))] if rows else None
    if rows and "ans_lang" in rows[0]:
        out["ans_lang"] = _mean(float(r["ans_lang"] > 0.5) for r in rows if r["ans_lang"] is not None)
    return out


def score_dir(results_dir: Path, count_tokens: Callable[[str], int], predict=None) -> dict[str, dict]:
    """``{task: summary}`` for every ``samples_mleff_*.jsonl`` under ``results_dir``; the latest file per task wins."""
    files = {}
    for f in sorted(Path(results_dir).rglob("samples_mleff_*.jsonl")):
        files[SAMPLES.search(f.name).group(1)] = f
    by_task = defaultdict(list)
    for task, f in sorted(files.items()):
        by_task[task] = score_samples(f, count_tokens, task.endswith("_nothink"), predict)
    return {t: summarize(r) for t, r in sorted(by_task.items())}
