# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Scorer parity: the vendored ``plugin/scoring.py`` vs the reference scorer on benchmark-style replies.

Both scorers run in one subprocess (the reference tree ships its own ``nemotron`` package), on the same
interpreter, so they see the same optional deps. ``math-verify`` decides symbolic equivalence when installed (both
fall back to normalised strings otherwise). The IFEval cases need ``lm-eval``, ``langdetect`` and
``immutabledict`` in that interpreter (``ANCHORED_REFERENCE_PYTHON``); without them that test skips.
"""

from __future__ import annotations

import json
import random

import pytest

from tests.steps.rl.nemo_rl.anchored_rlvr.reference import SCORING_PY, needs_reference, run_reference

pytestmark = needs_reference

SCRIPT = f"""
import importlib.util
from nemotron.recipes.latent.loop.bench import score as ref_score

spec = importlib.util.spec_from_file_location("_anchored_vendored_scoring", {str(SCORING_PY)!r})
vendored = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = vendored
spec.loader.exec_module(vendored)

def run(fn, row, text):
    try:
        return fn(row, text)
    except Exception as e:  # identical failures count as identical behaviour
        return "error:" + type(e).__name__ + ":" + str(e)[:200]

MODS = ("lm_eval", "langdetect", "immutabledict", "math_verify")
deps = {{m: importlib.util.find_spec(m) is not None for m in MODS}}
pairs = []
for case in payload:
    if case.get("ifeval") and not (deps["lm_eval"] and deps["langdetect"] and deps["immutabledict"]):
        pairs.append(None)
        continue
    pairs.append([run(ref_score, case["row"], case["text"]), run(vendored.score, case["row"], case["text"])])
result = {{"deps": deps, "pairs": pairs}}
"""


def _wrap(rng: random.Random, inner: str) -> str:
    lead = rng.choice(["", "Let me think.\n", "We compute step by step: 3 + 4 = 7.\n\n", "**Solution.** "])
    tail = rng.choice(["", ".", "\n", " Done."])
    return lead + inner + tail


def math_cases(rng: random.Random) -> list[dict]:
    golds = [
        "42",
        "1234",
        "0",
        "-7",
        "3.5",
        "\\frac{1}{2}",
        "\\sqrt{2}",
        "(1,2)",
        "x^2+1",
        "3\\pi",
        "\\dfrac{3}{4}",
        "10\\%",
        "\\{1,2,3\\}",
        "2^{10}",
        "\\text{(B)}",
        "[1, 2]",
        "e^{i\\pi}",
        "\\infty",
        "5\\sqrt{3}",
        "12",
    ]
    variants = {
        "42": ["42", "42.0", "\\$42", "forty-two", "41", "042"],
        "1234": ["1,234", "1234", "1 234", "1235"],
        "3.5": ["7/2", "\\frac{7}{2}", "3.50", "3.4"],
        "\\frac{1}{2}": ["0.5", "\\dfrac12", "1/2", "\\frac{2}{4}", "\\frac12", "0.25"],
        "\\sqrt{2}": ["\\sqrt2", "2^{1/2}", "1.414", "\\sqrt{3}"],
        "(1,2)": ["(1, 2)", "[1,2]", "(2,1)"],
        "x^2+1": ["1+x^2", "x^{2}+1", "x^2-1"],
        "3\\pi": ["3 \\pi", "\\pi \\cdot 3", "9.42"],
        "10\\%": ["10%", "0.1", "10"],
        "[1, 2]": ["[1,2]", "[2, 1]", "(1, 2)"],
    }
    cases = []
    for gold in golds:
        options = variants.get(gold, [gold]) + [gold, "", "\\text{none}"]
        for v in options:
            for fmt in ("boxed", "answer_tag", "json", "bare", "nested", "two_boxed"):
                if fmt == "boxed":
                    text = _wrap(rng, f"The answer is \\boxed{{{v}}}")
                elif fmt == "answer_tag":
                    text = _wrap(rng, f"<answer>{v}</answer>")
                elif fmt == "json":
                    text = _wrap(rng, f'```json\n{{"answer": "{v}"}}\n```')
                elif fmt == "bare":
                    text = v
                elif fmt == "nested":
                    text = f"So \\boxed{{\\text{{{v}}}}}"
                else:
                    text = f"First \\boxed{{{rng.choice(golds)}}}, finally \\boxed{{{v}}}"
                cases.append({"row": {"label": gold}, "text": text})
    long_bare = "x" * 250
    cases += [
        {"row": {"label": "42"}, "text": long_bare},
        {"row": {"label": "42"}, "text": "   "},
        {"row": {"label": None}, "text": "anything"},
        {"row": {"label": "42"}, "text": "\\boxed{42"},
    ]
    return cases


def letter_cases(rng: random.Random) -> list[dict]:
    cases = []
    for letters in ("ABCD", "ABCDEFGHIJ"):
        for gold in letters:
            for v in (
                gold,
                rng.choice(letters),
                f"({gold})",
                f"{gold})",
                f"{gold}: the second option",
                f"{gold.lower()}",
                f"\\text{{{gold}}}",
                f"Option {gold}",
                f"{gold}.",
                "None of these",
            ):
                for text in (f"Reasoning...\n\\boxed{{{v}}}", f"The correct choice is {v}", v):
                    cases.append({"row": {"label": gold}, "text": text})
    return cases


IFEVAL_DOCS = [
    {
        "key": 1,
        "prompt": "Write a sentence about apples without commas.",
        "instruction_id_list": ["punctuation:no_comma", "keywords:existence"],
        "kwargs": [{}, {"keywords": ["apple"]}],
    },
    {
        "key": 2,
        "prompt": "Answer in lowercase only.",
        "instruction_id_list": ["change_case:english_lowercase"],
        "kwargs": [{}],
    },
    {
        "key": 3,
        "prompt": "Give exactly 3 bullet points.",
        "instruction_id_list": ["detectable_format:number_bullet_lists"],
        "kwargs": [{"num_bullets": 3}],
    },
    {
        "key": 4,
        "prompt": "Write at least 12 words, all capitals.",
        "instruction_id_list": ["length_constraints:number_words", "change_case:english_capital"],
        "kwargs": [{"relation": "at least", "num_words": 12}, {}],
    },
    {
        "key": 5,
        "prompt": "Include a title in double angular brackets and end with the phrase.",
        "instruction_id_list": ["detectable_format:title", "startend:end_checker"],
        "kwargs": [{}, {"end_phrase": "Is there anything else I can help with?"}],
    },
    {
        "key": 6,
        "prompt": "Respond in English, wrap it in double quotes.",
        "instruction_id_list": ["language:response_language", "startend:quotation"],
        "kwargs": [{"language": "en"}, {}],
    },
    {
        "key": 7,
        "prompt": "Mention the keyword banana at least twice.",
        "instruction_id_list": ["keywords:frequency"],
        "kwargs": [{"keyword": "banana", "frequency": 2, "relation": "at least"}],
    },
]

IFEVAL_REPLIES = [
    "apples are red and sweet",
    "Apples, pears and plums are fruits",
    "* one\n* two\n* three",
    "* one\n* two",
    "THIS IS A RESPONSE WITH MANY WORDS THAT ARE ALL WRITTEN IN CAPITAL LETTERS TODAY",
    "<<My Title>>\nSome text here. Is there anything else I can help with?",
    '"This answer is written in plain English and quoted."',
    "banana bread uses a ripe banana",
    "banana",
    "",
    "**bold intro**\nall lowercase body text\nfinal line",
    "Une réponse en français.",
]


def ifeval_cases() -> list[dict]:
    cases = []
    prefix = "ifeval:"
    for doc in IFEVAL_DOCS:
        for text in IFEVAL_REPLIES:
            cases.append({"row": {"label": prefix + json.dumps(doc)}, "text": text, "ifeval": True})
            cases.append({"row": {"label": None, "ifeval": doc}, "text": text, "ifeval": True})
    return cases


@pytest.fixture(scope="module")
def parity():
    rng = random.Random(0)
    cases = math_cases(rng) + letter_cases(rng) + ifeval_cases()
    out = run_reference(SCRIPT, cases)
    return cases, out


def test_scorer_parity_math_and_multiple_choice(parity) -> None:
    cases, out = parity
    compared = 0
    for case, pair in zip(cases, out["pairs"]):
        if case.get("ifeval"):
            continue
        ref, ours = pair
        assert ours == ref, (case, ref, ours)
        compared += 1
    assert compared >= 300, compared
    # the cases must exercise both outcomes, not only one
    accs = [p[0]["acc"] for c, p in zip(cases, out["pairs"]) if not c.get("ifeval") and isinstance(p[0], dict)]
    assert 0 < sum(accs) < len(accs)


def test_scorer_parity_ifeval(parity) -> None:
    cases, out = parity
    deps = out["deps"]
    if not (deps["lm_eval"] and deps["langdetect"] and deps["immutabledict"]):
        pytest.skip(
            f"IFEval scorer deps missing in {out and 'the reference interpreter'}: {deps} "
            "(set ANCHORED_REFERENCE_PYTHON to a python with lm-eval, langdetect, immutabledict)"
        )
    compared = 0
    for case, pair in zip(cases, out["pairs"]):
        if not case.get("ifeval"):
            continue
        ref, ours = pair
        assert ours == ref, (case, ref, ours)
        compared += 1
    assert compared == len(IFEVAL_DOCS) * len(IFEVAL_REPLIES) * 2
