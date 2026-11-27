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

"""lm-eval hooks for the ``mleff_*`` tasks (prompts, docs, scoring).

Every prompt is rendered here with the model's own chat template and sent raw to ``/v1/completions``, so thinking
ON / OFF is set by the template's ``enable_thinking`` switch, not by a server default. The template comes from
``MLEFF_TOKENIZER`` (``<hf repo>[@<revision>]``), which the step sets from ``model.tokenizer``.

Scoring reads only the text after the end-of-thinking marker. lm-eval logs the raw generation (thinking included)
with ``--log_samples``, so token counts and answer language are computed afterwards from the same samples
(``scoring.py``). Never set ``think_end_token`` on the model: lm-eval would strip the trace before logging it.
"""

from __future__ import annotations

import functools
import os
import re

# ---------------------------------------------------------------- prompts
# GSM8K has no instruction field: these mirror CohereLabs/global-mgsm's, so GSM8K and MGSM prompts match.
GSM_INSTRUCTION = {
    "en": "Solve this math problem. Give the reasoning steps before giving the final answer on the last line by "
    'itself in the format of "Answer:". Do not add anything other than the integer answer after "Answer:".',
    "hi": "इस गणित के प्रश्न को हल करें। अंतिम उत्तर देने से पहले तर्क के चरण बताएँ, "
    'और अंतिम उत्तर अंतिम पंक्ति में अकेले "उत्तर:" के प्रारूप में दें। '
    '"उत्तर:" के बाद पूर्णांक उत्तर के अलावा कुछ भी न जोड़ें।',
}
ANSWER_PREFIX = {"en": "Answer", "vi": "Đáp án", "hi": "उत्तर"}

POLYMATH_INSTRUCTION = {
    "en": "Note: Please put the final answer in the $\\boxed{}$.",
    "vi": "Lưu ý: Vui lòng đặt câu trả lời cuối cùng trong $\\boxed{}$.",
    "hi": "ध्यान दें: कृपया अंतिम उत्तर को $\\boxed{}$ में लिखें।",
}

MCQ_INSTRUCTION = {
    "en": "Answer the following multiple-choice question. Think step by step, "
    "then give the letter of the correct option in \\boxed{}.",
    "vi": "Trả lời câu hỏi trắc nghiệm sau. Hãy suy nghĩ từng bước, sau đó đưa "
    "chữ cái của phương án đúng vào \\boxed{}.",
    "hi": "निम्नलिखित बहुविकल्पीय प्रश्न का उत्तर दें। चरण-दर-चरण सोचें, फिर सही " "विकल्प का अक्षर \\boxed{} में दें।",
}

# VMLU's own zero-shot prompt (ZaloAI-Jaist/VMLU code_benchmark/test_prompt.py): preamble, question, the five
# choice slots as given (with their "A." labels, blank when missing), then "Đáp án:".
VMLU_PREAMBLE = "Chỉ đưa ra chữ cái đứng trước câu trả lời đúng (A, B, C, D hoặc E) của câu hỏi trắc nghiệm sau: "

LETTERS = "ABCDEFGHIJ"


@functools.cache
def _tokenizer(spec: str):
    from transformers import AutoTokenizer

    repo, _, rev = spec.partition("@")
    return AutoTokenizer.from_pretrained(repo, revision=rev or None, trust_remote_code=True)


def render(user_text: str, thinking: bool) -> str:
    tok = _tokenizer(os.environ["MLEFF_TOKENIZER"])
    return tok.apply_chat_template(
        [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def gsm_text(doc: dict) -> str:
    return f"{doc['instruction']}\n\n{doc['question']}"


def polymath_text(doc: dict) -> str:
    return f"{doc['question']}\n{POLYMATH_INSTRUCTION[doc['lang']]}"


def mcq_text(doc: dict) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(doc["options"]))
    return f"{MCQ_INSTRUCTION[doc['lang']]}\n\n{doc['question']}\n\n{opts}"


def vmlu_text(doc: dict) -> str:
    c = list(doc["choices_raw"]) + [""] * (5 - len(doc["choices_raw"]))
    return f"{VMLU_PREAMBLE}\n\n{doc['question']}\n\n {c[0]}\n {c[1]}\n {c[2]}\n {c[3]}\n {c[4]}\nĐáp án:"


def arena_text(doc: dict) -> str:
    return doc["prompt"]


def _prompt(text_fn, cond: str, doc: dict) -> str:
    return render(text_fn(doc), thinking=cond == "think")


gsm_think = functools.partial(_prompt, gsm_text, "think")
gsm_nothink = functools.partial(_prompt, gsm_text, "nothink")
polymath_think = functools.partial(_prompt, polymath_text, "think")
polymath_nothink = functools.partial(_prompt, polymath_text, "nothink")
mcq_think = functools.partial(_prompt, mcq_text, "think")
mcq_nothink = functools.partial(_prompt, mcq_text, "nothink")
vmlu_think = functools.partial(_prompt, vmlu_text, "think")
vmlu_nothink = functools.partial(_prompt, vmlu_text, "nothink")
arena_think = functools.partial(_prompt, arena_text, "think")
arena_nothink = functools.partial(_prompt, arena_text, "nothink")


# ---------------------------------------------------------------- docs
def _lang_of(dataset) -> str:
    return dataset.config_name.split("_")[0]


def process_mgsm(dataset):
    lang = _lang_of(dataset)
    return dataset.map(
        lambda d: {"lang": lang, "answer_prefix": ANSWER_PREFIX[lang], "gold": str(d["answer"]).strip()}
    )


def _gsm8k_docs(dataset, lang: str):
    """GSM8K-format rows ("... #### 18") as MGSM-style docs in ``lang``."""
    return dataset.map(
        lambda d: {
            "lang": lang,
            "instruction": GSM_INSTRUCTION[lang],
            "answer_prefix": ANSWER_PREFIX[lang],
            "gold": d["answer"].split("####")[-1].strip().replace(",", ""),
        }
    )


def process_gsm8k_en(dataset):  # openai/gsm8k main, full test (1,319)
    return _gsm8k_docs(dataset, "en")


def process_gsm8k_hi(dataset):  # nvidia/GSM8K-Hi, the same 1,319 items in Hindi
    return _gsm8k_docs(dataset, "hi")


def process_polymath(dataset):
    lang = _lang_of(dataset)
    return dataset.map(lambda d: {"lang": lang, "gold": d["answer"]})


def process_mmluprox(dataset):
    lang = _lang_of(dataset)

    def f(d):
        opts = [d[f"option_{i}"] for i in range(10)]
        return {"lang": lang, "options": [o for o in opts if o is not None and str(o) != "None"], "gold": d["answer"]}

    return dataset.map(f)


def process_milu(dataset):
    """ai4bharat/MILU (Hindi): four options; the target is "option<k>". Scored generatively like MMLU-ProX."""
    return dataset.map(
        lambda d: {
            "lang": "hi",
            "options": [d[f"option{i}"] for i in range(1, 5)],
            "gold": LETTERS[int(d["target"][-1]) - 1],
        }
    )


def process_vmlu(dataset):
    """VMLU validation split (744 items). Choices carry an "A. " prefix, kept as given for VMLU's own prompt."""
    return dataset.map(lambda d: {"lang": "vi", "choices_raw": list(d["choices"]), "gold": d.get("answer") or ""})


def process_arena(dataset):
    lang = _lang_of(dataset)
    return dataset.map(lambda d: {"lang": lang})


# ---------------------------------------------------------------- parsing
# Qwen3.5 / Nemotron close thinking with </think>; Gemma 4 with <channel|> (the request sets
# skip_special_tokens=False so the marker survives).
THINK_CLOSE = ("</think>", "<channel|>")
SPECIAL = re.compile(r"<\|?/?[A-Za-z_]+\|?>|<\|[^>]*\|>")
DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
NUM = re.compile(r"-?\d[\d.,\s]*\d|-?\d")
MCQ_PAREN = re.compile(r"\(([A-J])\)")
MCQ_BARE = re.compile(r"\b([A-J])\b")


def split_thinking(text: str) -> tuple[str, str, bool]:
    """Return (thinking, answer, closed). With no end-of-thinking marker, everything is thinking."""
    best, marker = -1, ""
    for m in THINK_CLOSE:
        i = text.rfind(m)
        if i > best:
            best, marker = i, m
    if best < 0:
        return "", SPECIAL.sub("", text).strip(), False
    return text[:best], SPECIAL.sub("", text[best + len(marker) :]).strip(), True


def last_boxed(s: str) -> str | None:
    i = s.rfind("\\boxed")
    j = s.find("{", i) if i >= 0 else -1
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1 : k]
    return None


def to_number(s: str) -> float | None:
    """Last number in ``s``; Devanagari digits, and thousands separators written as ``,`` or ``.`` (vi)."""
    m = NUM.findall(s.translate(DIGITS).replace(" ", " "))
    if not m:
        return None
    t = m[-1].replace(" ", "")
    t = re.sub(r"[.,]", "", t) if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", t) else t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def mcq_pred(ans: str) -> str | None:
    """Option letter from the post-thinking answer text, or None."""
    box = last_boxed(ans)
    if box:
        m = re.search(r"[A-J]", box.replace("\\text", ""))
        if m:
            return m.group(0)
    m = MCQ_PAREN.findall(ans) or MCQ_BARE.findall(ans[-200:])
    return m[-1] if m else None


def _answer(results: list[str]) -> tuple[str, dict]:
    _, ans, closed = split_thinking(results[0])
    return ans, {"think_closed": float(closed)}


def process_gsm_results(doc: dict, results: list[str]) -> dict:
    ans, out = _answer(results)
    cand = last_boxed(ans)
    if cand is None:
        idx = max((ans.rfind(p) for p in {doc["answer_prefix"], *ANSWER_PREFIX.values()}), default=-1)
        cand = ans[idx:] if idx >= 0 else ans
    pred, gold = (to_number(cand) if cand else None), to_number(doc["gold"])
    out["acc"] = float(pred is not None and gold is not None and abs(pred - gold) < 1e-6)
    out["parsed"] = float(pred is not None)
    return out


def process_polymath_results(doc: dict, results: list[str]) -> dict:
    ans, out = _answer(results)
    cand = last_boxed(ans)
    out["parsed"], out["acc"] = float(cand is not None), 0.0
    if cand is None:
        return out
    try:
        from math_verify import parse, verify

        out["acc"] = float(
            bool(verify(parse("$" + str(doc["gold"]) + "$"), parse("$" + cand.translate(DIGITS) + "$")))
        )
    except Exception:  # math_verify missing or unparsable: exact match
        out["acc"] = float(cand.strip().translate(DIGITS) == str(doc["gold"]).strip())
    return out


def process_mcq_results(doc: dict, results: list[str]) -> dict:
    ans, out = _answer(results)
    pred = mcq_pred(ans)
    out["parsed"], out["acc"] = float(pred is not None), float(pred == doc["gold"])
    return out


def process_vmlu_results(doc: dict, results: list[str]) -> dict:
    """VMLU's own answer rule: the first standalone A-E letter of the post-thinking answer."""
    ans, out = _answer(results)
    m = re.search(r"(?<![A-Za-z])([A-E])(?![A-Za-z])", ans)
    pred = m.group(1) if m else None
    out["parsed"], out["acc"] = float(pred is not None), float(pred == doc["gold"])
    return out


def process_arena_results(doc: dict, results: list[str]) -> dict:
    """m-ArenaHard: generation only; quality is judged pairwise afterwards (``arena_judge.py``)."""
    ans, out = _answer(results)
    out["answered"] = float(bool(ans))
    return out
