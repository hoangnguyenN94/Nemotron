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

import contextlib
import io
import logging
import os
import shutil
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from nemotron.steps.eval.mr_l2.constants import IN_LANGUAGE_THRESHOLD
from nemotron.steps.eval.mr_l2.parser import is_choice_only_span, mcq_alphabet
from nemotron.steps.eval.mr_l2.strip import is_allowed_remainder, strip_thinking
from nemotron.steps.eval.mr_l2.textnorm import (
    collapse_ws,
    has_distinctive_vietnamese_diacritics,
    has_vietnamese_diacritics,
    is_numeric_or_symbol,
    strip_vietnamese_diacritics,
    tokenize_words,
)
from nemotron.steps.eval.mr_l2.types import LanguageScore, TaskKind

LOGGER = logging.getLogger(__name__)

# Minimum alphabetic characters for a remainder to count as a language claim
# when the detector returns None. Script-agnostic; not a per-language rule.
_LETTER_MASS = 4

# Official FastText language-id model. Downloaded once into the user cache.
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
LID_FILENAME = "lid.176.bin"
_LID_MIN_BYTES = 1_000_000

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
    "ind": "id",
    "msa": "id",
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
    """Map a dominant non-Latin script to an ISO code.

    Hangul is Korean and kana is Japanese, even when Han characters are more
    numerous. Han with neither of those is Chinese. Latin is left to the
    lexical adapter.
    """

    min_letters: int = _LETTER_MASS

    def detect(self, text: str) -> str | None:
        counts: dict[str, int] = {}
        kana = 0
        hangul = 0
        for ch in text or "":
            if not ch.isalpha():
                continue
            cp = ord(ch)
            if _is_kana(cp):
                kana += 1
                continue
            if _is_hangul(cp):
                hangul += 1
                continue
            lang = _lang_for_char(ch)
            if not lang:
                continue
            counts[lang] = counts.get(lang, 0) + 1
        # Hangul and kana decide Korean and Japanese even when Han characters dominate.
        if hangul >= self.min_letters:
            return "ko"
        if kana >= 2:
            return "ja"
        if not counts:
            return None
        lang, n = max(counts.items(), key=lambda item: item[1])
        return lang if n >= self.min_letters else None


def _is_kana(cp: int) -> bool:
    return (
        0x3040 <= cp <= 0x30FF
        or 0x31F0 <= cp <= 0x31FF
        or 0xFF66 <= cp <= 0xFF9D
    )


def _is_hangul(cp: int) -> bool:
    return 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F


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


# --- Latin adapter (offline). Not consulted by the scoring formula itself. ---

_VI_FUNCTION = {
    "khong",
    "duoc",
    "nguoi",
    "nhung",
    "trong",
    "mot",
    "cua",
    "cho",
    "voi",
    "nay",
    "viec",
    "nhu",
    "thi",
    "dang",
    "cung",
    "hay",
    "neu",
    "khi",
    "tai",
    "tren",
    "duoi",
    "sau",
    "truoc",
    "lam",
    "den",
    "roi",
    "nua",
    "rat",
    "bang",
    "hoac",
    "giua",
    "ngoai",
    "theo",
    "qua",
    "van",
    "biet",
    "giai",
    "toan",
    "tinh",
    "phai",
    "dung",
    "sai",
    "vay",
    "the",
    "de",
    "tu",
    "ra",
    "vao",
    "lai",
    "con",
    "cai",
    "cac",
    "nhieu",
    "it",
    "hon",
    "nhat",
    "moi",
    "da",
    "se",
    "la",
    "va",
    "bi",
    "do",
    "vi",
}
_VI_STRONG = {w for w in _VI_FUNCTION if len(w) >= 4}
_VI_WEAK = {w for w in _VI_FUNCTION if len(w) < 4}

_EN_FUNCTION = {
    "the",
    "and",
    "of",
    "to",
    "in",
    "is",
    "that",
    "for",
    "with",
    "as",
    "on",
    "at",
    "this",
    "from",
    "by",
    "or",
    "an",
    "be",
    "are",
    "was",
    "were",
    "been",
    "have",
    "has",
    "had",
    "not",
    "but",
    "if",
    "we",
    "you",
    "they",
    "it",
    "will",
    "would",
    "can",
    "should",
    "then",
    "than",
    "into",
    "its",
    "our",
    "their",
    "there",
    "which",
    "because",
    "solve",
    "step",
    "answer",
    "therefore",
    "thus",
    "hence",
}


# Indonesian function words. Checked on the raw token so Vietnamese diacritics
# cannot fold into this list.
_ID_FUNCTION = frozenset(
    {
        "yang",
        "dan",
        "untuk",
        "ini",
        "adalah",
        "dengan",
        "tidak",
        "dari",
        "pada",
        "atau",
        "akan",
        "juga",
        "dapat",
        "dalam",
        "sebagai",
        "bahwa",
        "sudah",
        "karena",
        "jika",
        "maka",
        "oleh",
        "telah",
        "masih",
        "hanya",
        "sangat",
        "tentang",
        "antara",
        "setelah",
        "sebelum",
        "mereka",
        "kami",
        "kita",
        "anda",
        "bukan",
        "jadi",
        "kemudian",
        "tersebut",
        "berikut",
        "yaitu",
        "merupakan",
        "jawaban",
        "langkah",
        "menyelesaikan",
        "berpikir",
        "masalah",
    }
)


@dataclass(frozen=True)
class HeuristicDetector:
    """Offline Latin adapter: Vietnamese, English, and Indonesian.

    Other Latin languages return None. ``None`` is no signal, not a language
    id — the scorer does not invent ``und``.
    """

    def detect(self, text: str) -> str | None:
        blob = (text or "").strip()
        if not blob or is_numeric_or_symbol(blob):
            return None
        vi_strong = 0
        vi_weak = 0
        en = 0
        idn = 0
        for raw in tokenize_words(blob):
            folded = strip_vietnamese_diacritics(raw).lower()
            if has_distinctive_vietnamese_diacritics(raw):
                vi_strong += 1
                continue
            if folded in _VI_STRONG:
                vi_strong += 1
                continue
            if folded in _VI_WEAK and has_vietnamese_diacritics(raw):
                vi_strong += 1
                continue
            if not has_vietnamese_diacritics(raw) and raw.casefold() in _ID_FUNCTION:
                idn += 1
                continue
            if folded in _EN_FUNCTION:
                en += 1
                continue
            if folded in _VI_WEAK:
                vi_weak += 1
        vi = vi_strong + (vi_weak if vi_strong else 0)
        scores = {"vi": vi, "en": en, "id": idn}
        best_n = max(scores.values())
        if best_n == 0:
            return None
        winners = [code for code, n in scores.items() if n == best_n]
        if len(winners) == 1:
            return winners[0]
        return None


class FastTextDetector:
    """FastText lid.176. A missing model or an unmapped label is no signal."""

    def __init__(self, model_path: str) -> None:
        self._model = None
        try:
            import fasttext  # type: ignore

            # load_model writes a warning to stderr; the model object is what we need.
            with contextlib.redirect_stderr(io.StringIO()):
                self._model = fasttext.load_model(model_path)
        except Exception:
            self._model = None

    def detect(self, text: str) -> str | None:
        blob = (text or "").strip()
        if not blob or is_numeric_or_symbol(blob) or self._model is None:
            return None
        return _predict_label(self._model, blob.replace("\n", " "))


def lid_model_path() -> Path:
    """Path of the default lid.176 model.

    ``FASTTEXT_LID_MODEL`` wins. ``TAU2_FASTTEXT_LID_MODEL_PATH`` is used when
    that file is already on disk. Otherwise the model lives in the user cache.
    """
    override = os.environ.get("FASTTEXT_LID_MODEL") or os.environ.get("MR_L2_FASTTEXT_MODEL")
    if override:
        return Path(override).expanduser()
    tau = os.environ.get("TAU2_FASTTEXT_LID_MODEL_PATH")
    if tau:
        tau_path = Path(tau).expanduser()
        if tau_path.is_file():
            return tau_path
    cache_root = os.environ.get("XDG_CACHE_HOME")
    base = Path(cache_root).expanduser() if cache_root else Path.home() / ".cache"
    return base / "nemotron" / "fasttext" / LID_FILENAME


def _model_ready(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= _LID_MIN_BYTES
    except OSError:
        return False


def ensure_lid_model(path: Path | None = None) -> Path | None:
    """Return the lid.176 file, downloading it once when it is missing."""
    dest = (path or lid_model_path()).expanduser()
    if _model_ready(dest):
        return dest
    tmp = dest.with_name(dest.name + ".part")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(LID_URL, timeout=180) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out)
        if not _model_ready(tmp):
            tmp.unlink(missing_ok=True)
            return None
        tmp.replace(dest)
        return dest
    except Exception:
        tmp.unlink(missing_ok=True)
        LOGGER.warning("FastText lid model is not available at %s", dest)
        return dest if _model_ready(dest) else None


def _predict_label(model, text: str) -> str | None:
    """Top label from a supervised FastText model.

    fasttext-wheel 0.9.2 calls ``np.array(..., copy=False)``, which raises on
    NumPy 2. The C++ binding is used when that happens.
    """
    try:
        labels, _probs = model.predict(text, k=1)
    except ValueError:
        predictions = model.f.predict(text + "\n", 1, 0.0, "strict")
        if not predictions:
            return None
        _prob, label = predictions[0]
        return _iso639_1(label)
    if len(labels) == 0:
        return None
    return _iso639_1(labels[0])


def _iso639_1(label: object) -> str | None:
    code = str(label).split("__label__")[-1]
    code = code.split("-")[0].split("_")[0].lower()
    mapped = _ISO3_TO_1.get(code, code)
    if len(mapped) == 2 and mapped.isalpha():
        return mapped
    return None


_DEFAULT: LanguageDetector | None = None


def _offline_detector() -> LanguageDetector:
    return CascadingDetector((ScriptDetector(), HeuristicDetector()))


def default_detector() -> LanguageDetector:
    """FastText lid.176, then script, then the Latin adapter.

    The model is resolved from ``FASTTEXT_LID_MODEL`` or downloaded into the
    user cache. Script and the Latin adapter run only when FastText has no signal.
    """
    global _DEFAULT
    if _DEFAULT is not None:
        return _DEFAULT
    path = ensure_lid_model()
    if path is None:
        LOGGER.info("L2 language id: script + Latin adapter")
        _DEFAULT = _offline_detector()
        return _DEFAULT
    fasttext_det = FastTextDetector(str(path))
    if fasttext_det._model is None:
        LOGGER.info("L2 language id: script + Latin adapter")
        _DEFAULT = _offline_detector()
        return _DEFAULT
    LOGGER.info("L2 language id: FastText %s", path)
    _DEFAULT = CascadingDetector((fasttext_det, ScriptDetector(), HeuristicDetector()))
    return _DEFAULT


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
