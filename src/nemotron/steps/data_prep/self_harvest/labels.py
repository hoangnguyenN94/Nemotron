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

"""Per-prompt labels of a harvest (the reference harvester's labelling).

Answer rows (a plain reference, or none): the final answer of every finished sample is extracted (``\\boxed{}``,
``<answer>``, fenced JSON; the scorer's ``extract_final``) and ``select_label`` picks the label:

- ``verified``: some sample's answer is equivalent to the reference; keep = those samples, label = the first one's
  own answer (value and exact span);
- ``majority``: no reference, and the largest cluster of equivalent answers holds ≥ ``min_agreement`` of the finished
  samples; keep = that cluster;
- ``majority_ref_mismatch``: a reference that no sample matches, but the samples agree (kept for diagnostics; import
  mode uses only ``verified`` / ``majority``);
- none (``source`` None) otherwise.

Checked rows are verified by their scorer, a sample is correct when it is finished, has a reply and passes:
``ifeval:`` (lm-eval's IFEval checkers, prompt-level strict), ``toolcall:`` (the next action matches) and ``code:``
(the program passes every unit test). The label value is the reference itself; ``agreement`` is the share of samples
that pass.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.scoring import (
    CODE_PREFIX,
    IFEVAL_PREFIX,
    TOOLCALL_PREFIX,
    FinalAnswer,
    equivalent,
    extract_final,
    ifeval_doc,
    ifeval_score,
)


@dataclass
class Label:
    span: str | None
    """Training target (the answer with its wrapper), or None when unlabeled / for checked rows."""
    value: str | None
    source: str | None
    """"verified", "majority", "majority_ref_mismatch" or None."""
    agreement: float
    """Answer rows: share of finished samples in the largest equivalence cluster. Checked rows: share that pass."""
    keep: list[int]
    """Samples whose answer matches the label; their traces are the model's explanations."""
    correct: list[bool | None]
    """Per-sample match against the reference (None without a reference)."""
    majority_matches_reference: bool | None

    def to_dict(self) -> dict:
        return asdict(self)


def _clusters(finals: Sequence[FinalAnswer | None]) -> list[list[int]]:
    clusters: list[list[int]] = []
    for i, final in enumerate(finals):
        if final is None:
            continue
        for cluster in clusters:
            if equivalent(finals[cluster[0]].value, final.value):
                cluster.append(i)
                break
        else:
            clusters.append([i])
    return sorted(clusters, key=len, reverse=True)


def select_label(finals: Sequence[FinalAnswer | None], reference: str | None, min_agreement: float) -> Label:
    """Label a prompt from its samples' final answers (None = unfinished or no parseable answer)."""
    correct = [None if reference is None else (f is not None and equivalent(reference, f.value)) for f in finals]
    clusters = _clusters(finals)
    finished = sum(f is not None for f in finals)
    agreement = len(clusters[0]) / finished if clusters else 0.0
    majority = clusters[0] if clusters else []
    majority_ok = None if reference is None or not majority else bool(correct[majority[0]])

    if reference is not None and any(correct):
        keep = [i for i, ok in enumerate(correct) if ok]
        first = finals[keep[0]]
        return Label(first.span, first.value, "verified", agreement, keep, correct, majority_ok)
    if majority and agreement >= min_agreement:
        first = finals[majority[0]]
        source = "majority" if reference is None else "majority_ref_mismatch"
        return Label(first.span, first.value, source, agreement, majority, correct, majority_ok)
    return Label(None, None, None, agreement, [], correct, majority_ok)


def checked_label(reference: str, samples: Sequence[dict[str, Any]], passes) -> Label:
    """A row verified by a scorer: ``passes(reference, reply)`` per finished sample with a reply."""
    correct = [bool(s.get("finished") and s.get("post") and passes(reference, s["post"])) for s in samples]
    keep = [i for i, ok in enumerate(correct) if ok]
    agreement = len(keep) / max(1, len(samples))
    return Label(None, reference, "verified" if keep else None, agreement, keep, correct, None)


def _ifeval_passes(reference: str, text: str) -> bool:
    return bool(ifeval_score(ifeval_doc(reference), text)["prompt_strict"])


def _toolcall_passes(reference: str, text: str) -> bool:
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import matches

    return bool(matches(reference, text))


def _code_passes(reference: str, text: str) -> bool:
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.codeexec import passes

    return bool(passes(reference, text))


CHECKERS = ((IFEVAL_PREFIX, _ifeval_passes), (TOOLCALL_PREFIX, _toolcall_passes), (CODE_PREFIX, _code_passes))


def final_of(sample: dict[str, Any]) -> FinalAnswer | None:
    """A sample's final answer: extracted from the reply of a finished sample, else None."""
    return extract_final(sample.get("post") or "") if sample.get("finished") else None


def label_samples(reference: str | None, samples: Sequence[dict[str, Any]], min_agreement: float = 0.75) -> Label:
    """The label of one prompt from its samples ({trace, post, finished}); see the module docstring."""
    for prefix, passes in CHECKERS:
        if (reference or "").startswith(prefix):
            return checked_label(reference, samples, passes)
    return select_label([final_of(s) for s in samples], reference, min_agreement)
