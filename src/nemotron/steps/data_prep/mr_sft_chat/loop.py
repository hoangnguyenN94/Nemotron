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

"""Loop / word tokenize for SFT filtering.

Prefers ``eval/mr_l2`` when that tree is on PYTHONPATH. The Lepton source
tarball for ``data_prep/mr_sft_chat`` only ships ``steps/data_prep``, so this
module carries a byte-identical fallback of ``is_loop`` and ``tokenize_words``.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

try:
    from nemotron.steps.eval.mr_l2.closure import is_loop
    from nemotron.steps.eval.mr_l2.textnorm import tokenize_words
except ImportError:  # data_prep tarball does not include steps/eval
    LOOP_NGRAM = 4
    LOOP_MIN_COUNT = 8
    LOOP_COVERAGE = 0.25
    LOOP_CONSECUTIVE = 6

    def tokenize_words(text: str) -> list[str]:
        folded = unicodedata.normalize("NFC", text or "")
        return [w for w in re.findall(r"[^\W_]+", folded, flags=re.UNICODE) if w]

    def _ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
        if len(words) < n:
            return []
        return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]

    def is_loop(thinking: str, n: int = LOOP_NGRAM) -> bool:
        words = [w.lower() for w in tokenize_words(thinking)]
        grams = _ngrams(words, n)
        if not grams:
            return False
        counts = Counter(grams)
        top, freq = counts.most_common(1)[0]
        if freq >= LOOP_MIN_COUNT and (freq * n) / max(len(words), 1) >= LOOP_COVERAGE:
            return True
        run = 0
        prev: tuple[str, ...] | None = None
        for g in grams:
            if g == prev:
                run += 1
            else:
                run = 1
                prev = g
            if run >= LOOP_CONSECUTIVE:
                return True
        return False

__all__ = ["is_loop", "tokenize_words"]
