"""Automatic MT quality checks for Gate RL v2 Vietnamese questions.

Scores DAPO / Skywork / STEM MCQA pool shards: Vietnamese LID, number/LaTeX
preservation, MCQ option letters, and leftover English function words.
Does not call a translator. Does not write gold onto train rows.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from native_reasoning.data.filters import script_ok_vi
from native_reasoning.data.hints import number_set
from native_reasoning.data.io import read_jsonl, write_json
from native_reasoning.eval.lid import default_detector
from native_reasoning.eval.textnorm import collapse_ws, has_distinctive_vietnamese_diacritics

LATEX_CMD = re.compile(r"\\[a-zA-Z]+")
# A choice label is "A)" / "(A)" / "[A]" after whitespace, or "A." at the
# start of a line. A sentence such as "then A." is a name, not an option.
_CHOICE_BRACKET = re.compile(r"(?:(?<=^)|(?<=\s))(?:[\(\[]([A-J])[\)\]]|([A-J])[\)\]])")
_CHOICE_LINE = re.compile(r"(?m)^[ \t]*([A-J])\.(?=\s)")
EN_LEFTOVER = frozenset(
    {
        "the",
        "and",
        "of",
        "to",
        "in",
        "is",
        "that",
        "for",
        "with",
        "this",
        "from",
        "which",
        "because",
        "solve",
        "following",
        "problem",
        "answer",
        "therefore",
        "thus",
        "hence",
        "given",
        "find",
        "what",
        "how",
        "many",
        "each",
        "into",
        "than",
        "then",
    }
)
WORD = re.compile(r"[A-Za-zÀ-ỹ]+")
SOURCES = ("dapo_math", "skywork_or1_math", "nemotron_rl_mcqa")
SHARDS = {
    "dapo_math": "pool/dapo_math.jsonl",
    "skywork_or1_math": "pool/skywork_or1_math.jsonl",
    "nemotron_rl_mcqa": "pool/nemotron_rl_mcqa_stem.jsonl",
}
ISSUE_KEYS = (
    "lid_not_vi",
    "no_diacritics",
    "numbers_missing",
    "latex_missing",
    "options_mismatch",
    "script_bad",
    "en_leftover",
    "empty_vi",
)


def latex_cmds(text: str) -> set[str]:
    return set(LATEX_CMD.findall(text or ""))


def option_letters(text: str) -> list[str]:
    blob = text or ""
    marks: list[tuple[int, str]] = []
    for match in _CHOICE_BRACKET.finditer(blob):
        letter = match.group(1) or match.group(2)
        marks.append((match.start(), letter.upper()))
    for match in _CHOICE_LINE.finditer(blob):
        marks.append((match.start(), match.group(1).upper()))
    marks.sort()
    return [letter for _, letter in marks]


def en_leftover_words(vi: str) -> list[str]:
    hits: list[str] = []
    for raw in WORD.findall(vi or ""):
        folded = raw.lower()
        if folded in EN_LEFTOVER:
            hits.append(folded)
    return hits


def numbers_ok(english: str, vietnamese: str) -> bool:
    src = number_set(english)
    if not src:
        return True
    return src <= number_set(vietnamese)


def latex_ok(english: str, vietnamese: str) -> bool:
    src = latex_cmds(english)
    if not src:
        return True
    return src <= latex_cmds(vietnamese)


def options_ok(english: str, vietnamese: str) -> bool:
    src = option_letters(english)
    if len(src) < 2:
        return True
    return src == option_letters(vietnamese)


def score_pair(english: str, vietnamese: str, *, detector: Any | None = None) -> dict[str, Any]:
    det = detector or default_detector()
    vi = (vietnamese or "").strip()
    en = english or ""
    leftover = en_leftover_words(vi)
    lid = det.detect(vi) if vi else None
    issues: list[str] = []
    if not vi:
        issues.append("empty_vi")
    if lid not in {None, "vi"}:
        issues.append("lid_not_vi")
    if vi and not has_distinctive_vietnamese_diacritics(vi):
        issues.append("no_diacritics")
    if not numbers_ok(en, vi):
        issues.append("numbers_missing")
    if not latex_ok(en, vi):
        issues.append("latex_missing")
    if not options_ok(en, vi):
        issues.append("options_mismatch")
    if vi and not script_ok_vi(vi):
        issues.append("script_bad")
    if leftover:
        issues.append("en_leftover")
    return {
        "lid": lid,
        "vi_diacritics": has_distinctive_vietnamese_diacritics(vi),
        "numbers_ok": numbers_ok(en, vi),
        "latex_ok": latex_ok(en, vi),
        "options_ok": options_ok(en, vi),
        "script_ok": (not vi) or script_ok_vi(vi),
        "en_leftover_n": len(leftover),
        "en_leftover": leftover[:8],
        "len_en": len(en),
        "len_vi": len(vi),
        "unchanged": bool(vi) and collapse_ws(vi) == collapse_ws(en),
        "issues": issues,
    }


def _row_texts(row: Mapping[str, Any]) -> tuple[str, str]:
    vi = str(row.get("question") or row.get("unassisted_user") or "").strip()
    en = str(row.get("english_question") or "").strip()
    return en, vi


def audit_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    source: str,
    sample_n: int = 4,
) -> dict[str, Any]:
    detector = default_detector()
    n = 0
    issue_n = Counter()
    flag_n = Counter()
    samples: dict[str, list[dict[str, Any]]] = {k: [] for k in ISSUE_KEYS}
    good: list[dict[str, Any]] = []
    len_ratio_sum = 0.0
    n_ratio = 0
    for row in rows:
        en, vi = _row_texts(row)
        if not en and not vi:
            continue
        n += 1
        scored = score_pair(en, vi, detector=detector)
        for key in scored["issues"]:
            issue_n[key] += 1
            if len(samples[key]) < sample_n:
                samples[key].append(_sample(row, en, vi, scored))
        if scored["numbers_ok"]:
            flag_n["numbers_ok"] += 1
        if scored["latex_ok"]:
            flag_n["latex_ok"] += 1
        if scored["options_ok"]:
            flag_n["options_ok"] += 1
        if scored["script_ok"]:
            flag_n["script_ok"] += 1
        if scored["lid"] == "vi":
            flag_n["lid_vi"] += 1
        if scored["vi_diacritics"]:
            flag_n["vi_diacritics"] += 1
        if scored["en_leftover_n"] == 0:
            flag_n["no_en_leftover"] += 1
        if scored["len_en"]:
            len_ratio_sum += scored["len_vi"] / scored["len_en"]
            n_ratio += 1
        if not scored["issues"] and len(good) < sample_n:
            good.append(_sample(row, en, vi, scored))
    pct = {k: round(100.0 * v / n, 2) if n else 0.0 for k, v in flag_n.items()}
    pct_issue = {k: round(100.0 * issue_n.get(k, 0) / n, 2) if n else 0.0 for k in ISSUE_KEYS}
    return {
        "source": source,
        "n": n,
        "pct": pct,
        "pct_issue": pct_issue,
        "n_issue": dict(issue_n),
        "mean_len_ratio": round(len_ratio_sum / n_ratio, 3) if n_ratio else None,
        "samples_good": good,
        "samples_issue": {k: v for k, v in samples.items() if v},
    }


def _sample(row: Mapping[str, Any], en: str, vi: str, scored: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "item_id": row.get("item_id"),
        "en": en[:360],
        "vi": vi[:360],
        "issues": list(scored.get("issues") or []),
        "lid": scored.get("lid"),
        "en_leftover": scored.get("en_leftover"),
        "missing_numbers": sorted(number_set(en) - number_set(vi))[:12],
        "missing_latex": sorted(latex_cmds(en) - latex_cmds(vi))[:12],
        "en_options": option_letters(en)[:12],
        "vi_options": option_letters(vi)[:12],
    }


def audit_tree(root: str | Path, *, sources: Sequence[str] = SOURCES, sample_n: int = 4) -> dict[str, Any]:
    dest = Path(root)
    by_source: dict[str, Any] = {}
    for source in sources:
        rel = SHARDS.get(source)
        if not rel:
            continue
        path = dest / rel
        if not path.is_file():
            by_source[source] = {"source": source, "n": 0, "missing": str(path)}
            continue
        print(f"mt_audit {dest.name} {source} {path}", flush=True)
        by_source[source] = audit_rows(read_jsonl(path), source=source, sample_n=sample_n)
        print(
            f"mt_audit_done {dest.name} {source} n={by_source[source]['n']} issues={by_source[source]['n_issue']}",
            flush=True,
        )
    summary = dest / "reports" / "summary.json"
    dropped = {}
    n_pool = None
    patch = None
    mt_model = None
    if summary.is_file():
        blob = json.loads(summary.read_text(encoding="utf-8"))
        dropped = blob.get("dropped_reasons") or {}
        n_pool = blob.get("n_pool")
        patch = blob.get("patch")
        mt_model = blob.get("mt_model")
    return {
        "root": str(dest),
        "n_pool": n_pool,
        "patch": patch,
        "mt_model": mt_model,
        "pipeline_dropped": dropped,
        "sources": by_source,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roots", required=True, help="Comma-separated Gate RL v2 trees")
    p.add_argument("--sources", default=",".join(SOURCES))
    p.add_argument("--sample-n", type=int, default=4)
    args = p.parse_args(argv)
    sources = tuple(part.strip() for part in args.sources.split(",") if part.strip())
    reports: list[dict[str, Any]] = []
    for raw in args.roots.split(","):
        root = Path(raw.strip())
        if not root:
            continue
        report = audit_tree(root, sources=sources, sample_n=args.sample_n)
        out = root / "reports" / "mt_quality.json"
        if root.is_dir():
            write_json(out, report)
            print(f"wrote {out}", flush=True)
        reports.append(report)
    print(json.dumps({"trees": reports}, ensure_ascii=False, indent=2), flush=True)
    print("MT_AUDIT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
