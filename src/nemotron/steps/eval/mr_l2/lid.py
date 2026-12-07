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

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from nemotron.steps.eval.mr_l2.constants import IN_LANGUAGE_THRESHOLD
from nemotron.steps.eval.mr_l2.parser import is_choice_only_span, mcq_alphabet
from nemotron.steps.eval.mr_l2.strip import is_allowed_remainder, strip_thinking
from nemotron.steps.eval.mr_l2.textnorm import (
    collapse_ws,
    is_numeric_or_symbol,
    strip_vietnamese_diacritics,
    tokenize_words,
)
from nemotron.steps.eval.mr_l2.types import LanguageScore, TaskKind

# Minimum alphabetic characters for a remainder to count as a language claim
# when the detector returns None. Script-agnostic; not a per-language rule.
_LETTER_MASS = 4

# ISO 639-2 / FastText extras → ISO 639-1. Not a language policy.
_ISO3_TO_1 = {
    "vie": "vi",
    "eng": "en",
    "hin": "hi",
    "fra": "fr",
    "spa": "es",
    "deu": "de",
    "rus": "ru",
    "zho": "zh",
    "cmn": "zh",
    "jpn": "ja",
    "kor": "ko",
    "tha": "th",
    "ara": "ar",
}


class LanguageDetector(Protocol):
    """Return an ISO 639-1 code, or None if this backend has no signal."""

    def detect(self, text: str) -> str | None: ...


@dataclass(frozen=True)
class CascadingDetector:
    """First non-None backend wins. Swap/reorder freely; the scorer does not care."""

    detectors: tuple[LanguageDetector, ...]

    def detect(self, text: str) -> str | None:
        blob = (text or "").strip()
        if not blob or is_numeric_or_symbol(blob):
            return None
        for det in self.detectors:
            lang = det.detect(blob)
            if lang:
                return lang
        return None


@dataclass(frozen=True)
class ScriptDetector:
    """Map a dominant *non-Latin* Unicode script to an ISO code.

    Latin is left to a lexical/model backend (script is not a language).
    The label only needs to be comparable to the L2 target: Han vs vi is a miss
    even if Han is labeled zh rather than ja.
    """

    min_letters: int = _LETTER_MASS

    def detect(self, text: str) -> str | None:
        counts: dict[str, int] = {}
        for ch in text or "":
            if not ch.isalpha():
                continue
            lang = _lang_for_char(ch)
            if not lang:
                continue
            counts[lang] = counts.get(lang, 0) + 1
        if not counts:
            return None
        lang, n = max(counts.items(), key=lambda item: item[1])
        return lang if n >= self.min_letters else None


def _lang_for_char(ch: str) -> str | None:
    cp = ord(ch)
    if 0x0900 <= cp <= 0x097F:
        return "hi"
    if 0x0980 <= cp <= 0x09FF:
        return "bn"
    if 0x0E00 <= cp <= 0x0E7F:
        return "th"
    if 0x0400 <= cp <= 0x052F or 0x2DE0 <= cp <= 0x2DFF or 0xA640 <= cp <= 0xA69F:
        return "ru"
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F:
        return "ar"
    if 0x0590 <= cp <= 0x05FF:
        return "he"
    if 0x0370 <= cp <= 0x03FF:
        return "el"
    if 0xAC00 <= cp <= 0xD7AF:
        return "ko"
    if 0x3040 <= cp <= 0x30FF:
        return "ja"
    if 0x3400 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF:
        return "zh"
    return None


# Character n-gram profiles. The model is language-agnostic: a language is a
# distribution over character bigrams and trigrams, not a word list. Vietnamese
# also absorbs its unaccented fold so không-dấu prose still maps to vi.
_NGRAM_SAMPLES = {
    "en": (
        "The generator produces a rotating magnetic field when the three phase "
        "current flows through the stator. She has sixteen eggs and eats three, "
        "so thirteen remain in the basket. First solve the equation step by step, "
        "then check the result. Therefore the answer follows from the difference. "
        "We should compare both sides before deciding which value is larger."
    ),
    "vi": (
        "Cô ấy còn mười ba quả trứng sau khi ăn hết ba quả trong rổ. Trước hết "
        "hãy giải từng bước rồi kiểm tra lại kết quả. Nếu không được thì tính lại "
        "từ đầu cho đến khi ra đáp án đúng. Người ta thường cộng các số hạng rồi "
        "chia cho số phần bằng nhau."
    ),
    "fr": (
        "Elle soustrait trois oeufs et il reste treize dans le panier. D abord il "
        "faut resoudre le probleme etape par etape puis verifier le resultat. "
        "Donc la reponse est la difference entre les deux quantites."
    ),
    "es": (
        "Ella resta tres huevos y quedan trece en la cesta. Primero hay que "
        "resolver el problema paso a paso y despues comprobar el resultado. "
        "Por lo tanto la respuesta es la diferencia."
    ),
    "de": (
        "Sie zieht drei Eier ab und es bleiben dreizehn im Korb. Zuerst muss man "
        "die Aufgabe Schritt fuer Schritt loesen und dann das Ergebnis pruefen. "
        "Deshalb ist die Antwort die Differenz."
    ),
    "pt": (
        "Ela subtrai tres ovos e restam treze na cesta. Primeiro e preciso "
        "resolver o problema passo a passo e depois verificar o resultado. "
        "Portanto a resposta e a diferenca."
    ),
    "it": (
        "Lei sottrae tre uova e ne restano tredici nel cestino. Prima bisogna "
        "risolvere il problema passo dopo passo e poi controllare il risultato. "
        "Quindi la risposta e la differenza."
    ),
    "id": (
        "Dia mengurangi tiga telur dan tersisa tiga belas di keranjang. Pertama "
        "selesaikan soal langkah demi langkah lalu periksa hasilnya. Oleh karena "
        "itu jawabannya adalah selisih kedua bilangan itu."
    ),
    "nl": (
        "Zij trekt drie eieren af en er blijven dertien in de mand. Eerst moet je "
        "de opgave stap voor stap oplossen en daarna de uitkomst controleren. "
        "Daarom is het antwoord het verschil."
    ),
}
_NGRAM_ORDERS = (2, 3)
_NGRAM_SMOOTHING = 0.5
_NGRAM_MIN_LETTERS = 4
_NGRAM_MIN_GRAMS = 6
# Per-gram log-likelihood gap required before a language is claimed.
_NGRAM_MARGIN = 0.08


def _char_ngrams(text: str, order: int) -> list[str]:
    chars: list[str] = []
    for ch in (text or "").lower():
        if ch.isalpha():
            chars.append(ch)
        elif ch.isspace() and chars and chars[-1] != " ":
            chars.append(" ")
    blob = " ".join("".join(chars).split())
    padded = f" {blob} "
    if len(padded) < order:
        return []
    return [padded[i : i + order] for i in range(len(padded) - order + 1)]


def _ngram_profile(text: str, *, fold: bool = False) -> Counter[str]:
    counts: Counter[str] = Counter()
    for order in _NGRAM_ORDERS:
        counts.update(_char_ngrams(text, order))
    if fold:
        folded = strip_vietnamese_diacritics(text)
        for order in _NGRAM_ORDERS:
            counts.update(_char_ngrams(folded, order))
    return counts


def _build_ngram_model() -> tuple[dict[str, Counter[str]], dict[str, float], int]:
    profiles = {
        lang: _ngram_profile(text, fold=lang == "vi") for lang, text in _NGRAM_SAMPLES.items()
    }
    vocab: set[str] = set()
    for counts in profiles.values():
        vocab.update(counts)
    vocab_size = len(vocab)
    totals = {
        lang: sum(counts.values()) + _NGRAM_SMOOTHING * vocab_size
        for lang, counts in profiles.items()
    }
    return profiles, totals, vocab_size


_NGRAM_PROFILES, _NGRAM_TOTALS, _NGRAM_VOCAB = _build_ngram_model()


@dataclass(frozen=True)
class NgramDetector:
    """Offline character n-gram language id for Latin text.

    Scores bigrams and trigrams against one profile per language. ``None``
    means the text is too short or the top two languages are too close. The
    scorer does not invent ``und``. Non-Latin scripts are handled earlier by
    ``ScriptDetector``.
    """

    def detect(self, text: str) -> str | None:
        blob = (text or "").strip()
        if not blob or is_numeric_or_symbol(blob):
            return None
        if sum(ch.isalpha() for ch in blob) < _NGRAM_MIN_LETTERS:
            return None
        grams: list[str] = []
        for order in _NGRAM_ORDERS:
            grams.extend(_char_ngrams(blob, order))
        if len(grams) < _NGRAM_MIN_GRAMS:
            return None
        scored: list[tuple[float, str]] = []
        for lang, counts in _NGRAM_PROFILES.items():
            total = _NGRAM_TOTALS[lang]
            logp = 0.0
            for gram in grams:
                logp += math.log((counts.get(gram, 0) + _NGRAM_SMOOTHING) / total)
            scored.append((logp / len(grams), lang))
        scored.sort(reverse=True)
        best, runner = scored[0], scored[1]
        if best[0] - runner[0] < _NGRAM_MARGIN:
            return None
        return best[1]


# Old name kept so callers that constructed the word-list detector keep working.
HeuristicDetector = NgramDetector


class FastTextDetector:
    """FastText or GlotLID model. Both are fastText binaries.

    ``None`` from ``detect`` means no signal. A model that fails to load leaves
    ``_model`` empty so the caller can keep the n-gram detector instead.
    """

    def __init__(self, model_path: str, fallback: LanguageDetector | None = None) -> None:
        self._fallback = fallback
        self._model = None
        try:
            import fasttext  # type: ignore

            self._model = fasttext.load_model(model_path)
        except Exception:
            self._model = None

    def detect(self, text: str) -> str | None:
        blob = (text or "").strip()
        if not blob or is_numeric_or_symbol(blob):
            return None
        if self._model is None:
            return self._fallback.detect(blob) if self._fallback else None
        label = self._model.predict(blob.replace("\n", " "), k=1)[0][0]
        code = str(label).replace("__label__", "")
        for suffix in ("-Latn", "_Latn"):
            if code.endswith(suffix):
                code = code[: -len(suffix)]
        mapped = _ISO3_TO_1.get(code, code)
        if len(mapped) == 2 and mapped.isalpha():
            return mapped.lower()
        return self._fallback.detect(blob) if self._fallback else None


def lid_model_path() -> str | None:
    """First existing FastText or GlotLID file.

    ``MR_L2_LID_MODEL`` and ``FASTTEXT_LANGID_MODEL`` override the copy shipped
    next to this module (``lid.176.ftz`` or ``lid.176.bin``).
    """
    candidates: list[str] = []
    for key in ("MR_L2_LID_MODEL", "FASTTEXT_LANGID_MODEL"):
        value = os.environ.get(key, "").strip()
        if value:
            candidates.append(value)
    here = Path(__file__).resolve().parent
    candidates.extend([str(here / "lid.176.ftz"), str(here / "lid.176.bin")])
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _ngram_fallback() -> LanguageDetector:
    return CascadingDetector((ScriptDetector(), NgramDetector()))


_DEFAULT_DETECTOR: LanguageDetector | None = None


def default_detector() -> LanguageDetector:
    """FastText or GlotLID when the model loads, otherwise script plus n-gram."""
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None:
        fallback = _ngram_fallback()
        path = lid_model_path()
        if path is None:
            _DEFAULT_DETECTOR = fallback
        else:
            loaded = FastTextDetector(path, fallback=fallback)
            _DEFAULT_DETECTOR = loaded if loaded._model is not None else fallback
    return _DEFAULT_DETECTOR


def _word_weight(text: str) -> int:
    return max(1, len(tokenize_words(text)))


def _has_letter_mass(text: str, min_letters: int = _LETTER_MASS) -> bool:
    n = 0
    for ch in text or "":
        if ch.isalpha():
            n += 1
            if n >= min_letters:
                return True
    return False


# Diagnostic scripts still import this name.
_substantial_latin_prose = _has_letter_mass


def thinking_lang_ok_for_gate(score: LanguageScore) -> bool:
    """Hard-gate thinking check.

    Language identity is entirely in ``in_language_95`` (detector vs target).
    Empty thinking (no sentences) fails. Language-neutral remainders
    (math/code/options) leave n_scored=0 but n_sentences>0 and do not fail.
    Unidentified letter-mass with no ISO code is not a pass: the scorer sets
    share=0 when nothing was identified.
    """
    if not score.in_language_95:
        return False
    if score.n_scored >= 1:
        return True
    return score.n_sentences > 0


def score_thinking_language(
    thinking: str,
    target: str,
    question: str = "",
    detector: LanguageDetector | None = None,
    threshold: float = IN_LANGUAGE_THRESHOLD,
    options: Sequence[str | None] | None = None,
) -> LanguageScore:
    """
    Word-weighted LID after structural strip. Language-agnostic.

    1. Strip math, code, option recap, copied prompt text.
    2. Ask ``detector`` for an ISO code (any backend).
    3. Detector None + no letter mass → allowed, out of the denominator.
    4. Detector None + letter mass → unidentified (no ISO claim). Out of the
       denominator when *any* remainder was identified; if nothing was
       identified, share=0 (cannot confirm the target). The scorer never
       invents a language code.
    5. share = matching-word-mass / scored-word-mass; empty scored mass and
       no unidentified prose → 1.0.
    """
    det = detector or default_detector()
    langs: list[str | None] = []
    n_scored = 0
    n_allowed = 0
    n_unidentified = 0
    w_scored = 0
    w_match = 0
    pairs = strip_thinking(thinking, question, options)
    if not pairs:
        return LanguageScore(1.0, True, 0, 0, 0, ())

    for _, remainder in pairs:
        rem = (remainder or "").strip()
        if not rem or is_numeric_or_symbol(rem) or is_allowed_remainder(rem):
            n_allowed += 1
            langs.append(None)
            continue
        lang = det.detect(rem)
        if lang is None:
            if _has_letter_mass(rem):
                n_unidentified += 1
                langs.append(None)
                continue
            n_allowed += 1
            langs.append(None)
            continue
        n_scored += 1
        weight = _word_weight(rem)
        w_scored += weight
        langs.append(lang)
        if lang == target:
            w_match += weight

    if w_scored == 0:
        share = 0.0 if n_unidentified else 1.0
    else:
        share = w_match / w_scored
    return LanguageScore(
        share=share,
        in_language_95=share >= threshold,
        n_sentences=len(pairs),
        n_scored=n_scored,
        n_allowed=n_allowed,
        languages=tuple(langs),
    )


def detect_answer_language(
    span: str,
    requested: str,
    detector: LanguageDetector | None = None,
    *,
    task: TaskKind | str | None = None,
) -> tuple[str, bool]:
    """Return (answer_language, language_ok). Numeric and lone MCQ letters are exempt."""
    blob = collapse_ws(span or "")
    if not blob:
        return "empty", False
    if is_choice_only_span(blob, mcq_alphabet(task or "")):
        return "choice", True
    if is_numeric_or_symbol(blob):
        return "numeric", True
    det = detector or default_detector()
    lang = det.detect(blob) or "unknown"
    return lang, lang == requested
