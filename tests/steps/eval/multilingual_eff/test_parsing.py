#!/usr/bin/env python3
# /// script
# [tool.runspec]
# schema = "1"
# name = "steps/data_prep/self_harvest"
# image = "nvcr.io/nvidia/nemo-rl:v0.6.0"
#
# [tool.runspec.run]
# launch = "python"
#
# [tool.runspec.config]
# dir = "./config"
# default = "default"

"""Answer parsing and scoring of the ``mleff_*`` lm-eval tasks (``tasks/utils.py``)."""

from __future__ import annotations

import pytest

from nemotron.steps.eval.multilingual_eff.tasks import utils


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("reasoning</think>Answer: 12", ("reasoning", "Answer: 12", True)),
        ("a</think>b</think>Answer: 3", ("a</think>b", "Answer: 3", True)),  # last marker wins
        ("thought<channel|>final<turn|>", ("thought", "final", True)),  # Gemma 4
        ("never closed", ("", "never closed", False)),
    ],
)
def test_split_thinking(text: str, expected: tuple) -> None:
    assert utils.split_thinking(text) == expected


def test_last_boxed_handles_nesting_and_missing() -> None:
    assert utils.last_boxed("x \\boxed{1} y \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert utils.last_boxed("no box") is None
    assert utils.last_boxed("\\boxed{open") is None


@pytest.mark.parametrize(
    ("s", "n"),
    [
        ("Answer: 1,234", 1234.0),
        ("Đáp án: 1.234", 1234.0),
        ("उत्तर: १८", 18.0),
        ("x = 2,5", 2.5),
        ("-7", -7.0),
        ("none", None),
    ],
)
def test_to_number(s: str, n: float | None) -> None:
    assert utils.to_number(s) == n


def test_gsm_scorer_reads_only_the_answer_after_thinking() -> None:
    doc = {"gold": "18", "answer_prefix": "Answer"}
    assert utils.process_gsm_results(doc, ["Answer: 5 ... wait</think>Answer: 18"]) == {
        "think_closed": 1.0,
        "acc": 1.0,
        "parsed": 1.0,
    }
    unclosed = utils.process_gsm_results(doc, ["Answer: 18 but still thinking"])
    assert unclosed["think_closed"] == 0.0


def test_gsm_scorer_hindi_prefix() -> None:
    doc = {"gold": "18", "answer_prefix": "उत्तर"}
    assert utils.process_gsm_results(doc, ["</think>हल ...\nउत्तर: १८"])["acc"] == 1.0


@pytest.mark.parametrize(
    ("ans", "pred"),
    [("so \\boxed{C}", "C"), ("\\boxed{\\text{B}}", "B"), ("The answer is (D).", "D"), ("I think A", "A"), ("", None)],
)
def test_mcq_pred(ans: str, pred: str | None) -> None:
    assert utils.mcq_pred(ans) == pred


def test_vmlu_takes_the_first_standalone_letter() -> None:
    doc = {"gold": "B"}
    assert utils.process_vmlu_results(doc, ["</think>B. Hà Nội"])["acc"] == 1.0
    assert utils.process_vmlu_results(doc, ["</think>Đáp án: C"])["acc"] == 0.0


def test_polymath_falls_back_to_exact_match_without_math_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real = builtins.__import__

    def no_math_verify(name, *a, **k):
        if name == "math_verify":
            raise ImportError
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_math_verify)
    assert utils.process_polymath_results({"gold": "42"}, ["</think>\\boxed{42}"])["acc"] == 1.0
    assert utils.process_polymath_results({"gold": "42"}, ["</think>42"])["parsed"] == 0.0


def test_arena_answered() -> None:
    assert utils.process_arena_results({}, ["t</think>hello"]) == {"think_closed": 1.0, "answered": 1.0}
    assert utils.process_arena_results({}, ["no end"])["think_closed"] == 0.0


def test_render_uses_the_configured_template(monkeypatch: pytest.MonkeyPatch) -> None:
    class Tok:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
            return f"<u>{msgs[0]['content']}</u><think={enable_thinking}>"

    monkeypatch.setenv("MLEFF_TOKENIZER", "org/model@abc")
    monkeypatch.setattr(utils, "_tokenizer", lambda spec: Tok() if spec == "org/model@abc" else None)
    doc = {"instruction": "Solve.", "question": "1+1?"}
    assert utils.gsm_think(doc) == "<u>Solve.\n\n1+1?</u><think=True>"
    assert utils.gsm_nothink(doc) == "<u>Solve.\n\n1+1?</u><think=False>"
