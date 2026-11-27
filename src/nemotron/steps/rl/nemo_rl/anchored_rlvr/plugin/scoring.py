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

"""Verifiable-reward scorer for the anchored RLVR recipe (vendored, behaviour-identical).

Vendored from the reference implementation so this step does not depend on it. Each block below is a verbatim
copy; only the IFEval ``score`` was renamed ``ifeval_score``. The blocks:

- answer extraction and equivalence: ``FinalAnswer`` .. ``equivalent``
- reply parsing: ``BARE_ANSWER_CHARS``, ``ifeval_doc``, ``final_answer``
- lm-eval's IFEval checkers: ``ifeval_score``
- the row scorer: ``score``
- ``IFEVAL_PREFIX``

Dependencies: ``math-verify`` for symbolic math equivalence (without it math answers compare as normalised strings,
as in the original), and for IFEval rows ``lm-eval==0.4.8`` (only its three checker modules are loaded),
``langdetect``, ``immutabledict`` and ``nltk``::

    pip install --no-deps lm-eval==0.4.8 langdetect immutabledict "nltk>=3.9.1"

The module imports only the standard library at load time, so it can be imported (and tested) by file path.
The helpers after the vendored blocks (``reply_text``, ``score_reply``) are new: they turn a rollout's generated
token ids into the scored reply text.
"""

from __future__ import annotations

import ast
import functools
import importlib.machinery
import importlib.util
import json
import random
import re
import sys
from dataclasses import dataclass
from typing import Any

try:
    from math_verify import parse as _mv_parse
    from math_verify import verify as _mv_verify
except ImportError:  # math comparisons fall back to normalized strings
    _mv_parse = _mv_verify = None

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

IFEVAL_PREFIX = "ifeval:"
"""Reference of instruction-following prompts: this prefix + JSON {key, prompt, instruction_id_list, kwargs}."""


# ---------------------------------------------------------------------------
# Vendored: answer extraction and equivalence
# ---------------------------------------------------------------------------


@dataclass
class FinalAnswer:
    value: str
    """Inner content, used for comparison."""
    span: str
    """Exact text including its wrapper (``\\boxed{12}``, ``<answer>..</answer>``)."""
    kind: str


def split_think(text: str, open_tag: str = THINK_OPEN, close_tag: str = THINK_CLOSE) -> tuple[str, str, bool]:
    """Return (trace, answer section, finished). A trace that never closes was truncated. Tags default to <think>
    (Gemma 4: "<|channel>thought" / "<channel|>")."""
    head, sep, tail = text.partition(close_tag)
    if not sep:
        return text.replace(open_tag, "", 1).strip(), "", False
    return head.replace(open_tag, "", 1).strip(), tail.strip(), True


def _last_boxed(text: str) -> tuple[int, FinalAnswer] | None:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth = 0
    for i in range(start + len("\\boxed"), len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                inner = text[start + len("\\boxed{") : i]
                return start, FinalAnswer(inner.strip(), text[start : i + 1], "boxed")
    return None


_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.S)


_JSON_BLOCK = re.compile(r"```json\s*(.*?)```", re.S)


def extract_final(text: str) -> FinalAnswer | None:
    """The last final answer in ``text``, whichever supported wrapper it uses."""
    found = []
    if boxed := _last_boxed(text):
        found.append(boxed)
    for pattern, kind in ((_ANSWER_TAG, "answer_tag"), (_JSON_BLOCK, "json")):
        matches = list(pattern.finditer(text))
        if matches:
            m = matches[-1]
            found.append((m.start(), FinalAnswer(m.group(1).strip(), m.group(0), kind)))
    if not found:
        return None
    return max(found, key=lambda pair: pair[0])[1]


def _normalize(s: str) -> str:
    s = re.sub(r"\{/?eq\}", "", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:left|right|displaystyle|[,;!])", "", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "%")
    return re.sub(r"\s+", "", s).rstrip(".").lower()


_MCQ = re.compile(r"^\(?([a-j])(?:\)|:|\.|$)")


def _mcq_letter(s: str) -> str | None:
    m = _MCQ.match(_normalize(s))
    return m.group(1) if m else None


def _structure(s: str) -> str | None:
    """Canonical JSON for list/dict-like answers, or None."""
    for candidate in (s, "{" + s + "}"):
        for loader in (json.loads, ast.literal_eval):
            try:
                value = loader(candidate)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                continue
            if isinstance(value, (list, tuple, dict)):
                try:
                    return json.dumps(value, sort_keys=True, default=str).lower().replace(" ", "")
                except (TypeError, ValueError):  # e.g. {(1, 2): 3} from literal_eval: tuple keys crashed the env
                    return repr(value).lower().replace(" ", "")
    return None


def _math_equal(a: str, b: str) -> bool:
    if _mv_verify is None:
        return False
    try:
        gold, pred = _mv_parse(f"${a}$"), _mv_parse(f"${b}$")
        return bool(gold) and bool(pred) and bool(_mv_verify(gold, pred))
    except Exception:  # math_verify raises on pathological LaTeX and on timeouts
        return False


def equivalent(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    na, nb = _normalize(a), _normalize(b)
    if na == nb:
        return True
    la, lb = _mcq_letter(a), _mcq_letter(b)
    if la is not None and lb is not None:
        # Single letters compare as letters; "C: Licensing" vs "C" also counts.
        if len(na) == 1 or len(nb) == 1 or na.lstrip("(")[2:] == nb.lstrip("(")[2:]:
            return la == lb
    sa, sb = _structure(a), _structure(b)
    if sa is not None and sa == sb:
        return True
    return _math_equal(a, b)



# ---------------------------------------------------------------------------
# Vendored: reply parsing
# ---------------------------------------------------------------------------


BARE_ANSWER_CHARS = 200


def ifeval_doc(label: str) -> dict | None:
    """The IFEval-format constraint spec of an instruction-following label, else None."""
    return json.loads(label[len(IFEVAL_PREFIX) :]) if label and label.startswith(IFEVAL_PREFIX) else None


def final_answer(text: str) -> str | None:
    """The reply's final answer: a wrapped one (boxed, <answer>, json block), else a short bare reply.

    Reasoning-OFF replies often skip the wrapper ("144.9", '{"output": 3121}'); without the
    fallback they score 0 and any trained model "gains" by learning the format, not the answer.
    """
    final = extract_final(text)
    if final is not None:
        return final.value
    bare = text.strip()
    return bare if 0 < len(bare) <= BARE_ANSWER_CHARS else None



# ---------------------------------------------------------------------------
# Vendored: IFEval checks (``score`` renamed ``ifeval_score``)
# ---------------------------------------------------------------------------


@functools.cache
def _registry():
    if "lm_eval" in sys.modules:  # already imported (in full, or as the namespace below)
        root = list(sys.modules["lm_eval"].__path__)[0]
    else:
        spec = importlib.util.find_spec("lm_eval")  # locates the package without running its __init__
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("IFEval scoring needs: pip install --no-deps lm-eval==0.4.8 langdetect immutabledict")
        root = list(spec.submodule_search_locations)[0]
    for name, path in [("lm_eval", root), ("lm_eval.tasks", f"{root}/tasks")]:
        if name not in sys.modules:
            spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
            spec.submodule_search_locations = [path]
            sys.modules[name] = importlib.util.module_from_spec(spec)
    import langdetect
    from lm_eval.tasks.ifeval import instructions_registry

    langdetect.DetectorFactory.seed = 0  # langdetect samples; unseeded, a re-score can flip a language check

    return instructions_registry.INSTRUCTION_DICT


def _follows(doc: dict[str, Any], responses: list[str]) -> list[bool]:
    """Per instruction: does any of ``responses`` follow it (lm-eval's checker setup, verbatim).

    Checkers draw a random parameter when a kwarg is empty; seeded here (and the global state
    restored) so a reply always gets the same score."""
    state = random.getstate()
    try:
        random.seed(doc["key"])
        return _follows_seeded(doc, responses)
    finally:
        random.setstate(state)


def _follows_seeded(doc: dict[str, Any], responses: list[str]) -> list[bool]:
    out = []
    for index, instruction_id in enumerate(doc["instruction_id_list"]):
        instruction = _registry()[instruction_id](instruction_id)
        kwargs = {k: v for k, v in doc["kwargs"][index].items() if v}
        instruction.build_description(**kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=doc["prompt"])
        out.append(any(r.strip() and instruction.check_following(r) for r in responses))
    return out


def loose_variants(response: str) -> list[str]:
    """lm-eval's loose set: drop the first / last line and/or the ``*`` markup."""
    lines = response.split("\n")
    cut = ["\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()]
    return [response, response.replace("*", ""), *cut, *[c.replace("*", "") for c in cut]]


def ifeval_score(doc: dict[str, Any], response: str) -> dict[str, Any]:
    """prompt- and instruction-level, strict and loose (lm-eval's four IFEval metrics)."""
    strict = _follows(doc, [response])
    loose = _follows(doc, loose_variants(response))
    return {
        "prompt_strict": int(all(strict)),
        "prompt_loose": int(all(loose)),
        "inst_strict": strict,
        "inst_loose": loose,
    }



# ---------------------------------------------------------------------------
# Vendored: row scorer
# ---------------------------------------------------------------------------


TOOLCALL_PREFIX = "toolcall:"  # = plugin.toolcall.TOOLCALL_PREFIX
CODE_PREFIX = "code:"  # = plugin.codeexec.CODE_PREFIX


def score(row: dict[str, Any], text: str) -> dict[str, Any] | None:
    """{"acc": 0|1, ...} for a reply, or None for rows with nothing to check (chat).

    IFEval rows add lm-eval's four metrics (prompt / instruction level, strict / loose)."""
    if "ifeval" in row:
        res = ifeval_score(row["ifeval"], text)
        return {"acc": res["prompt_strict"], **res}
    if row["label"] is None:
        return None
    label = str(row["label"])
    if label.startswith(TOOLCALL_PREFIX):  # a next-action tool-use row, the reply's action is checked
        from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import matches

        return {"acc": int(matches(label, text))}
    if label.startswith(CODE_PREFIX):  # a code-generation row, the reply's program runs on the unit tests
        from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.codeexec import passes

        return {"acc": int(passes(label, text))}
    doc = ifeval_doc(row["label"])  # an instruction-following train/val row
    if doc is not None:
        res = ifeval_score(doc, text)
        return {"acc": res["prompt_strict"], **res}
    return {"acc": int(equivalent(row["label"], final_answer(text)))}



# ---------------------------------------------------------------------------
# New (not vendored): rollout tokens -> scored text
# ---------------------------------------------------------------------------


def reply_ids(gen: list[int], *, thinking: bool, close_id: int, eot_id: int) -> tuple[list[int] | None, bool]:
    """(reply token ids without the end of turn, whether the thinking closed) of one rollout's generated tokens.

    Thinking OFF: the whole generation is the reply. Thinking ON: the reply is what follows the first think-close
    token; a rollout that never closes its thinking, or ends its turn first, has no reply (``None``: scored wrong).
    Every end-of-turn token is dropped from the reply before decoding."""
    if not thinking:
        return [t for t in gen if t != eot_id], True
    for i, t in enumerate(gen):
        if t == eot_id:
            return None, False
        if t == close_id:
            return [x for x in gen[i + 1 :] if x != eot_id], True
    return None, False


def reply_text(gen: list[int], decode, *, thinking: bool, close_id: int, eot_id: int) -> tuple[str | None, bool]:
    """``reply_ids`` decoded with ``decode`` (the tokenizer's ``decode(ids, skip_special_tokens=True)``)."""
    ids, closed = reply_ids(gen, thinking=thinking, close_id=close_id, eot_id=eot_id)
    return (decode(ids) if ids is not None else None), closed


def score_reply(row: dict[str, Any], text: str | None) -> float:
    """Correctness c in [0, 1] of a reply: ``score``'s ``acc``; 0 with no reply or nothing to check.

    An unscorable reply counts as 0."""
    res = score(row, text) if text is not None else None
    return float(res["acc"]) if res is not None else 0.0
