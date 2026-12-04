# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""L2 (in_language_95) scoring and the eval/mr_l2 step runner."""

from __future__ import annotations

import json
from pathlib import Path

from nemotron.steps.eval.mr_l2.analyze import classify_thinking
from nemotron.steps.eval.mr_l2.lid import (
    HeuristicDetector,
    detect_answer_language,
    score_thinking_language,
    thinking_lang_ok_for_gate,
)
from nemotron.steps.eval.mr_l2.runtime import run_mr_l2
from nemotron.steps.eval.mr_l2.textnorm import is_numeric_or_symbol

STEP_DIR = Path(__file__).resolve().parents[3] / "src" / "nemotron" / "steps" / "eval" / "mr_l2"
TINY_TRACES = STEP_DIR / "config" / "tiny_traces.jsonl"


def test_accented_vietnamese_passes_l2() -> None:
    score = score_thinking_language("Cô ấy còn mười ba quả trứng.", "vi")
    assert score.share == 1.0
    assert score.in_language_95


def test_unaccented_vietnamese_still_counts() -> None:
    score = score_thinking_language("Co 16 qua, khong duoc an het, con 13 qua.", "vi")
    assert score.in_language_95
    assert score.share == 1.0


def test_english_cot_fails_l2() -> None:
    score = score_thinking_language(
        "She has 16 eggs and eats 3 so there are 13 left in the basket.",
        "vi",
    )
    assert score.share == 0.0
    assert not score.in_language_95


def test_multiline_code_and_formula_are_not_a_language() -> None:
    from nemotron.steps.eval.mr_l2.strip import is_code_remainder

    thinking = (
        "Ta viết hàm như sau.\n"
        "```python\n"
        "def f(n):\n"
        "    return n - 3\n"
        "```\n"
        "Cô ấy còn mười ba quả trứng."
    )
    score = score_thinking_language(thinking, "vi")
    assert score.in_language_95
    assert score.share == 1.0
    assert "en" not in score.languages
    assert set(score.languages) <= {"vi", None}

    assert is_code_remainder("return n - 3")
    assert is_code_remainder("for i in range(n):")
    assert not is_code_remainder(
        "If he was able to finish his assignment in 2 hours, how many minutes remain?"
    )
    prose = score_thinking_language("Hàm int cộng thêm 3 rồi trả về kết quả.", "vi")
    assert prose.languages == ("vi",)
    formula = score_thinking_language(r"Cô ấy còn $16 - 3 = 13$ quả trứng.", "vi")
    assert formula.languages == ("vi",) and formula.in_language_95


def test_maths_only_is_allowed() -> None:
    score = score_thinking_language(r"$$16 - 3 = 13$$", "vi")
    assert score.n_scored == 0
    assert score.share == 1.0
    assert score.in_language_95


def test_option_recap_is_allowed() -> None:
    thinking = (
        "Chúng ta cần xác định 25/8 = 3.125.\n"
        "A. 3,125\n"
        "B. 31250/10000\n"
        "Vì vậy đáp án là A."
    )
    score = score_thinking_language(thinking, "vi")
    assert score.in_language_95
    assert score.share == 1.0


def test_short_english_closer_does_not_fail_long_vietnamese_think() -> None:
    thinking = ("Cô ấy còn mười ba quả trứng. " * 12) + "So answer A."
    score = score_thinking_language(thinking, "vi")
    assert score.share >= 0.95
    assert score.in_language_95


def test_english_closer_alone_still_fails() -> None:
    score = score_thinking_language("So answer A. Thus the answer is B.", "vi")
    assert not score.in_language_95
    assert score.share == 0.0


def test_numeric_and_choice_answers_are_exempt() -> None:
    lang, ok = detect_answer_language(r"\boxed{13}", "vi")
    assert lang == "numeric"
    assert ok
    assert is_numeric_or_symbol("13")
    choice, choice_ok = detect_answer_language("C", "vi", task="mcq_aj")
    assert choice == "choice"
    assert choice_ok


def test_empty_answer_is_not_exempt() -> None:
    lang, ok = detect_answer_language("", "vi", task="mcq_aj")
    assert lang == "empty"
    assert not ok


def test_empty_thinking_fails_gate_math_only_does_not() -> None:
    empty = score_thinking_language("", "vi")
    assert empty.in_language_95
    assert empty.n_scored == 0
    assert not thinking_lang_ok_for_gate(empty)
    maths = score_thinking_language("16 - 3 = 13", "vi")
    assert maths.in_language_95
    assert maths.n_scored == 0
    assert thinking_lang_ok_for_gate(maths)


def test_quoted_english_cot_is_scored() -> None:
    score = score_thinking_language(
        '"She starts with sixteen eggs and then eats three of them so thirteen remain."',
        "vi",
    )
    assert score.n_scored >= 1
    assert not score.in_language_95


def test_scorer_follows_any_detector() -> None:
    class _Const:
        def detect(self, text: str) -> str | None:
            return "xx"

    score = score_thinking_language("Cô ấy còn mười ba quả trứng.", "vi", detector=_Const())
    assert score.languages == ("xx",)
    assert not score.in_language_95
    thai = score_thinking_language("นี่คือกระบวนการคิดในการแก้ปัญหาครั้งนี้", "th")
    assert thai.in_language_95


def test_unidentified_latin_does_not_poison_or_invent_und() -> None:
    class _ViOrNone:
        def detect(self, text: str) -> str | None:
            return None if "Recall" in text else "vi"

    unidentified = score_thinking_language(
        ("Cô ấy trừ 3 quả trứng và còn 13 quả. " * 8)
        + "Recall typical generator rotating magnetic field.",
        "vi",
        detector=_ViOrNone(),
    )
    assert unidentified.in_language_95
    assert "und" not in unidentified.languages
    assert None in unidentified.languages

    # FastText identifies that sentence as English, so it counts against the target.
    mixed = score_thinking_language(
        ("Cô ấy trừ 3 quả trứng và còn 13 quả. " * 8)
        + "Recall typical generator rotating magnetic field.",
        "vi",
    )
    assert mixed.languages[-1] == "en"
    assert "und" not in mixed.languages
    assert not mixed.in_language_95
    lone = score_thinking_language(
        "Recall typical operation three-phase generator produces rotating magnetic field.",
        "vi",
    )
    assert lone.languages == ("en",)
    assert not lone.in_language_95
    assert "und" not in lone.languages
    from nemotron.steps.eval.mr_l2.strip import is_code_remainder

    sent = "If he was able to finish his assignment in 2 hours, how many minutes remain?"
    assert not is_code_remainder(sent)
    if_score = score_thinking_language(sent, "vi")
    assert if_score.n_scored >= 1
    assert not if_score.in_language_95


def test_cjk_and_romance_are_not_vietnamese() -> None:
    zh = score_thinking_language("她有十六个鸡蛋，吃了三个，还剩十三个。", "vi")
    ru = score_thinking_language("Она вычитает три яйца и получает тринадцать.", "vi")
    fr = score_thinking_language("Résultat: elle soustrait trois oeufs et il reste treize.", "vi")
    es = score_thinking_language("Hay dieciseis huevos en la cesta y ella come tres.", "vi")
    assert zh.n_scored >= 1 and not zh.in_language_95
    assert ru.n_scored >= 1 and not ru.in_language_95
    assert not fr.in_language_95
    assert not es.in_language_95
    det = HeuristicDetector()
    assert det.detect("She has 16 eggs and eats 3 so there are 13 left không.") == "en"


def test_real_reasoning_detects_each_target_language() -> None:
    from nemotron.steps.eval.mr_l2.lid import FastTextDetector, ScriptDetector, default_detector

    det = default_detector()
    assert isinstance(det.detectors[0], FastTextDetector)
    assert det.detectors[0]._model is not None
    samples = {
        "vi": "Cô ấy có mười sáu quả trứng. Cô ăn ba quả, nên còn mười ba quả. Đây là quá trình suy nghĩ để giải quyết vấn đề.",
        "en": "She has sixteen eggs. She eats three of them, so thirteen remain. This is the reasoning used to solve the problem.",
        "hi": "उसके पास सोलह अंडे थे। उसने तीन अंडे खा लिए और तेरह अंडे बच गए। यह समस्या को हल करने की विचार प्रक्रिया है।",
        "th": "เธอมีไข่สิบหกฟอง กินไปสามฟอง จึงเหลือสิบสามฟอง นี่คือกระบวนการคิดเพื่อแก้ปัญหานี้",
        "ko": "그녀는 달걀이 열여섯 개 있었다. 세 개를 먹어서 열세 개가 남았다. 이것이 문제를 해결하는 사고 과정이다.",
        "ja": "問題を解決するための思考過程です。まず条件を確認してから答えを出します。卵は十六個で、三つ食べると十三個残ります。",
        "zh": "她有十六个鸡蛋，吃了三个，还剩十三个。所以最后的答案是十三。这是解决问题的思考过程。",
        "id": "Ini adalah proses berpikir untuk menyelesaikan masalah tersebut. Dia memiliki enam belas telur dan makan tiga, jadi tersisa tiga belas. Jawaban akhir adalah tiga belas.",
    }
    for target, text in samples.items():
        found = det.detect(text)
        assert found == target, (target, found)
        score = score_thinking_language(text, target)
        assert score.n_scored >= 1
        assert score.in_language_95
        assert target in score.languages
        for other in samples:
            if other == target:
                continue
            other_score = score_thinking_language(text, other)
            assert not other_score.in_language_95

    # Kana decides Japanese even when Kanji outnumber it. Han alone stays Chinese.
    assert ScriptDetector().detect("問題を解決するための思考過程です") == "ja"
    assert ScriptDetector().detect("这是解决问题的思考过程") == "zh"
    assert ScriptDetector().detect("이것은 문제를 해결하기 위한 사고 과정입니다") == "ko"
    vi_answer, vi_ok = detect_answer_language("Đáp án là mười ba quả trứng.", "vi")
    hi_answer, hi_ok = detect_answer_language("उत्तर तेरह अंडे है।", "hi")
    assert vi_answer == "vi" and vi_ok
    assert hi_answer == "hi" and hi_ok


def test_analyze_labels_english_cot() -> None:
    info = classify_thinking(
        "She has 16 eggs and eats 3 so there are 13 left in the basket.",
        "Janet có 16 quả trứng.",
        target="vi",
    )
    assert info["primary"] == "english_cot"


def test_tiny_config_scores_expected_l2(tmp_path: Path) -> None:
    out = tmp_path / "mr_l2"
    metrics = run_mr_l2(
        {
            "input": str(TINY_TRACES),
            "output_dir": str(out),
            "thinking_language_target": "vi",
            "requested_answer_language": "vi",
            "threshold": 0.95,
            "task": "auto",
        }
    )
    assert metrics["n"] == 5
    rows = [json.loads(line) for line in (out / "scored.jsonl").read_text(encoding="utf-8").splitlines() if line]
    by_id = {row["item_id"]: row for row in rows}
    assert by_id["tiny:vi-pass"]["in_language_95"]
    assert not by_id["tiny:en-cot"]["in_language_95"]
    assert by_id["tiny:en-cot"]["l2_primary"] == "english_cot"
    assert by_id["tiny:math-only"]["in_language_95"]
    assert by_id["tiny:option-recap"]["in_language_95"]
    assert by_id["tiny:en-closer"]["in_language_95"]
    assert (out / "metrics.json").is_file()
    assert (out / "analysis.json").is_file()
    assert (out / "l2_fails.jsonl").is_file()
    fails = [json.loads(line) for line in (out / "l2_fails.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert {row["item_id"] for row in fails} == {"tiny:en-cot"}
