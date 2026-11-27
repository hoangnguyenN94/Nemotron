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

"""m-ArenaHard pairwise judge (Arena-Hard-Auto style) on the ``mleff_arenahard_<lang>_<cond>`` samples.

Each candidate answer (thinking OFF) is compared with the same model's thinking-ON answer to the same prompt by an
OpenAI-compatible judge, in both orders to cancel position bias. Only the text after the end-of-thinking marker is
judged; an unclosed thinking block is an empty answer. The reference against itself is 50% by construction, so the
score reads as quality kept relative to thinking ON. Verdicts ``[[A>>B]] [[A>B]] [[A=B]] [[B>A]] [[B>>A]]`` count
win 1 / tie 0.5 / loss 0 per order; reported: win rate (%) with a 95% bootstrap interval over prompts.
Judgments are cached in ``arena_judge_<lang>_<cand>_vs_<ref>.jsonl`` next to the samples (resumable).
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import random
import re
import time
from pathlib import Path

SYSTEM = (
    "Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to "
    "the user prompt displayed below. You will be given assistant A's answer and assistant B's answer. Your job is "
    "to evaluate which assistant's answer is better.\n\n"
    "Begin your evaluation by generating your own answer to the prompt. You must provide your answers before "
    "judging any answers.\n\n"
    "When evaluating the assistants' answers, compare both assistants' answers with your answer. You must identify "
    "and correct any mistakes or inaccurate information.\n\n"
    "Then consider if the assistant's answers are helpful, relevant, and concise. Helpful means the answer "
    "correctly responds to the prompt or follows the instructions. Note when user prompt has any ambiguity or more "
    "than one interpretation, it is more helpful and appropriate to ask for clarifications or more information "
    "from the user than providing an answer based on assumptions. Relevant means all parts of the response closely "
    "connect or are appropriate to what is being asked. Concise means the response is clear and not verbose or "
    "excessive.\n\n"
    "Then consider the creativity and novelty of the assistant's answers when needed. Finally, identify any "
    "missing important information in the assistants' answers that would be beneficial to include when responding "
    "to the user prompt.\n\n"
    "The user prompt is written in {language}. An answer that is not in {language} (unless the prompt asks for "
    "another language) is a serious flaw.\n\n"
    "After providing your explanation, you must output only one of the following choices as your final verdict "
    "with a label:\n\n"
    "1. Assistant A is significantly better: [[A>>B]]\n2. Assistant A is slightly better: [[A>B]]\n"
    "3. Tie, relatively the same: [[A=B]]\n4. Assistant B is slightly better: [[B>A]]\n"
    "5. Assistant B is significantly better: [[B>>A]]\n\n"
    'Example output: "My final verdict is tie: [[A=B]]".'
)
USER = (
    "<|User Prompt|>\n{prompt}\n\n<|The Start of Assistant A's Answer|>\n{a}\n<|The End of Assistant A's "
    "Answer|>\n\n<|The Start of Assistant B's Answer|>\n{b}\n<|The End of Assistant B's Answer|>"
)
LANGUAGE = {"en": "English", "vi": "Vietnamese", "hi": "Hindi"}
VERDICT = re.compile(r"\[\[([AB<>=]+)\]\]")
SCORE_A = {"A>>B": 1.0, "A>B": 1.0, "A=B": 0.5, "B>A": 0.0, "B>>A": 0.0}


def load_answers(results_dir: Path, lang: str, cond: str) -> dict:
    files = sorted(Path(results_dir).rglob(f"samples_mleff_arenahard_{lang}_{cond}_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no mleff_arenahard_{lang}_{cond} samples under {results_dir}")
    from nemotron.steps.eval.multilingual_eff.tasks.utils import split_thinking

    out = {}
    for line in files[-1].open(encoding="utf-8"):
        s = json.loads(line)
        _, ans, closed = split_thinking(s["resps"][0][0])
        # thinking OFF: the template already closed the (empty) block, so the whole generation is the answer
        out[s["doc"]["question_id"]] = {
            "prompt": s["doc"]["prompt"],
            "answer": ans if closed or cond == "nothink" else "",
        }
    return out


def verdict(text: str) -> str | None:
    m = VERDICT.findall(text)
    return m[-1] if m and m[-1] in SCORE_A else None


def win_rate(done: dict) -> tuple[float, list[float], int]:
    """(win %, 95% bootstrap interval, prompts) from ``{(qid, order): verdict}``; order is cand_first / ref_first."""
    per_q = {}
    for (q, order), v in done.items():
        if v is not None:
            s = SCORE_A[v]
            per_q.setdefault(q, []).append(s if order == "cand_first" else 1 - s)
    scores = [sum(v) / len(v) for v in per_q.values()]
    if not scores:
        return float("nan"), [float("nan"), float("nan")], 0
    rng = random.Random(0)
    boots = sorted(sum(rng.choices(scores, k=len(scores))) / len(scores) for _ in range(1000))
    return 100 * sum(scores) / len(scores), [100 * boots[25], 100 * boots[974]], len(scores)


def _ask(cfg: dict, key: str, prompt: str, a: str, b: str, lang: str) -> str | None:
    import requests

    body = {
        "model": cfg["model"],
        "temperature": 0.0,
        "max_tokens": cfg.get("max_tokens", 16384),
        "messages": [
            {"role": "system", "content": SYSTEM.format(language=LANGUAGE[lang])},
            {"role": "user", "content": USER.format(prompt=prompt, a=a or "(empty)", b=b or "(empty)")},
        ],
    }
    for attempt in range(8):
        try:
            r = requests.post(cfg["url"], headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
            if r.status_code == 200:
                v = verdict(r.json()["choices"][0]["message"].get("content") or "")
                if v:
                    return v
        except requests.RequestException:
            pass
        time.sleep(min(60, 2**attempt))
    return None


def judge(results_dir: Path, langs: list[str], cfg: dict, cand: str = "nothink", ref: str = "think") -> dict:
    key = os.environ[cfg["api_key_env"]]
    summary = {}
    for lang in langs:
        c, r = load_answers(results_dir, lang, cand), load_answers(results_dir, lang, ref)
        cache = Path(results_dir) / f"arena_judge_{lang}_{cand}_vs_{ref}.jsonl"
        done = {}
        if cache.exists():
            for line in cache.open(encoding="utf-8"):
                j = json.loads(line)
                done[(j["qid"], j["order"])] = j["verdict"]
        jobs = [(q, o) for q in c if q in r for o in ("cand_first", "ref_first") if (q, o) not in done]

        def run(job):
            q, o = job
            a, b = (c[q]["answer"], r[q]["answer"]) if o == "cand_first" else (r[q]["answer"], c[q]["answer"])
            return q, o, _ask(cfg, key, c[q]["prompt"], a, b, lang)

        with cache.open("a", encoding="utf-8") as f, cf.ThreadPoolExecutor(cfg.get("concurrency", 16)) as ex:
            for q, o, v in ex.map(run, jobs):
                done[(q, o)] = v
                f.write(json.dumps({"qid": q, "order": o, "verdict": v}) + "\n")
                f.flush()
        rate, ci, n = win_rate(done)
        summary[lang] = {
            "win_rate": rate,
            "ci95": ci,
            "n": n,
            "failed_judgments": sum(v is None for v in done.values()),
            "empty_answers": sum(not x["answer"] for x in c.values()),
        }
        print(f"m-ArenaHard {lang}: {json.dumps(summary[lang])}", flush=True)
    return summary
