"""Rewrite English ``Answer:`` format cues to ``Đáp án:`` on Gate RL v2 pools.

Does not translate gold/labels. Does not overwrite Dataset v0, Gate RL v1,
the 8-gram vote tree, GLM full, or Kimi. Writes a sibling *dapan* tree.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from native_reasoning.data.io import write_json
from native_reasoning.data.schema import refuse_gold
from native_reasoning.eval.constants import GOLD_FIELDS

GATE_V2_MARKER = "gated_rl_v2"
ANSWER_CUE = "Đáp án"
ANSWER_CUE_RE = re.compile(r"(?<![A-Za-zÀ-ỹ])Answer(\s*[:：])", re.IGNORECASE)
TEXT_KEYS = ("question", "unassisted_user", "question_vi")
SKIP_KEYS = GOLD_FIELDS | {"label", "english_question", "canonical", "expected_answer"}
REWRITE_PREFIXES = ("pool/", "gold/", "cache/", "vote/")
SKIP_REWRITE_PREFIXES = ("audit/", "vote/attempts", "vote/labels")
FROZEN_SUFFIXES = (
    "/gated_rl",
    "/gated_rl_v2",
    "/gated_rl_v2_full",
    "/gated_rl_v2_kimi",
    "/dataset_v0",
    "/dataset_v0_glm53",
)


def rewrite_answer_cue(text: str) -> tuple[str, int]:
    """Replace format-cue ``Answer:`` with ``Đáp án:``. Leave other English alone."""
    n = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal n
        n += 1
        return f"{ANSWER_CUE}{match.group(1)}"

    return ANSWER_CUE_RE.sub(_sub, text or ""), n


def remaining_answer_cues(text: str) -> int:
    return len(ANSWER_CUE_RE.findall(text or ""))


def rewrite_record(record: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    out = dict(record)
    n = 0
    q_old = out.get("question")
    u_old = out.get("unassisted_user")
    synced = isinstance(q_old, str) and isinstance(u_old, str) and q_old == u_old
    for key in TEXT_KEYS:
        if key == "unassisted_user" and synced:
            continue
        value = out.get(key)
        if key in SKIP_KEYS or not isinstance(value, str):
            continue
        rewritten, k = rewrite_answer_cue(value)
        if k:
            out[key] = rewritten
            n += k
    if synced:
        out["unassisted_user"] = out.get("question")
    for key in SKIP_KEYS:
        if key in record:
            out[key] = record[key]
    if out.get("path") == "train" or "unassisted_user" in out:
        refuse_gold(out, where="answer-cue pool")
    return out, n


def _norm(path: str | Path) -> str:
    return str(Path(path)).replace("\\", "/").rstrip("/")


def assert_v2_src(path: str | Path) -> Path:
    src = Path(path)
    text = _norm(src)
    if GATE_V2_MARKER not in text:
        raise ValueError(f"src must be a Gate RL v2 tree: {src}")
    blocked = ("/dataset_v0/", "/dataset_v0_glm53/", "artifacts/dataset_v0")
    if any(part in text for part in blocked):
        raise ValueError(f"refusing Dataset v0 src: {src}")
    return src


def assert_answer_cue_out(path: str | Path) -> Path:
    dest = Path(path)
    text = _norm(dest)
    if GATE_V2_MARKER not in text:
        raise ValueError(f"answer-cue out must contain {GATE_V2_MARKER}: {dest}")
    name = dest.name.lower().replace("_", "")
    if "dapan" not in name:
        raise ValueError(f"answer-cue out must be a *dapan* tree, got {dest}")
    if any(text.endswith(suffix) for suffix in FROZEN_SUFFIXES):
        raise ValueError(f"refusing to overwrite frozen tree: {dest}")
    if "/dataset_v0" in text or "/dataset_v0_glm53" in text:
        raise ValueError(f"refusing Dataset v0: {dest}")
    if re.search(r"/gated_rl(?:/|$)", text) and GATE_V2_MARKER not in text:
        raise ValueError(f"refusing Gate RL v1: {dest}")
    return dest


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def should_rewrite(rel: str) -> bool:
    if not rel.endswith(".jsonl"):
        return False
    if any(rel.startswith(prefix) or f"/{prefix}" in f"/{rel}" for prefix in SKIP_REWRITE_PREFIXES):
        return False
    return any(rel.startswith(prefix) for prefix in REWRITE_PREFIXES)


def rewrite_jsonl(src: Path, dest: Path) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    n_rows = n_changed = n_subs = n_left = 0
    by_source: Counter[str] = Counter()
    labels_unchanged = 0
    with src.open(encoding="utf-8") as inf, tmp.open("w", encoding="utf-8") as out:
        for line in inf:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            before_label = rec.get("label")
            rewritten, k = rewrite_record(rec)
            if rewritten.get("label") != before_label:
                raise RuntimeError(f"label mutated in {src}: {rec.get('item_id')}")
            if "label" in rec:
                labels_unchanged += 1
            n_rows += 1
            n_subs += k
            if k:
                n_changed += 1
                by_source[str(rec.get("source") or "unk")] += 1
            blob = " ".join(str(rewritten.get(key) or "") for key in TEXT_KEYS)
            n_left += remaining_answer_cues(blob)
            out.write(json.dumps(rewritten, ensure_ascii=False) + "\n")
    tmp.replace(dest)
    return {
        "file": str(dest),
        "n_rows": n_rows,
        "n_changed": n_changed,
        "n_subs": n_subs,
        "n_answer_cue_left": n_left,
        "n_labels_kept": labels_unchanged,
        "by_source": dict(by_source),
    }


def patch_answer_cue_tree(src: str | Path, dest: str | Path) -> dict[str, Any]:
    src_path = assert_v2_src(src)
    if src_path.resolve() == Path(dest).resolve():
        raise ValueError(f"refuse in-place rewrite of {src_path}")
    dest_path = assert_answer_cue_out(dest)
    if not (src_path / "pool").is_dir():
        raise FileNotFoundError(f"missing pool dir: {src_path / 'pool'}")
    dest_path.mkdir(parents=True, exist_ok=True)
    file_reports: list[dict[str, Any]] = []
    copied: list[str] = []
    for path in sorted(src_path.rglob("*")):
        if not path.is_file():
            continue
        rel = _rel(src_path, path)
        if path.name.endswith(".tmp") or "/.git/" in f"/{rel}/":
            continue
        target = dest_path / rel
        if should_rewrite(rel):
            file_reports.append(rewrite_jsonl(path, target))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append(rel)
    totals = {
        "n_rows": sum(int(item["n_rows"]) for item in file_reports),
        "n_changed": sum(int(item["n_changed"]) for item in file_reports),
        "n_subs": sum(int(item["n_subs"]) for item in file_reports),
        "n_answer_cue_left": sum(int(item["n_answer_cue_left"]) for item in file_reports),
        "n_labels_kept": sum(int(item["n_labels_kept"]) for item in file_reports),
    }
    by_source: Counter[str] = Counter()
    for item in file_reports:
        by_source.update(item.get("by_source") or {})
    report = {
        "kind": "gate_rl_v2_answer_cue",
        "src": str(src_path),
        "out": str(dest_path),
        "cue": ANSWER_CUE,
        "files": file_reports,
        "copied": copied,
        "by_source": dict(by_source),
        **totals,
    }
    write_json(dest_path / "reports" / "answer_cue.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    report = patch_answer_cue_tree(args.src, args.out)
    slim = {k: v for k, v in report.items() if k not in {"files", "copied"}}
    slim["n_files_rewritten"] = len(report.get("files") or [])
    slim["n_copied"] = len(report.get("copied") or [])
    print(json.dumps(slim, indent=2, ensure_ascii=False))
    print(
        f"ANSWER_CUE_DONE changed={report['n_changed']} subs={report['n_subs']} "
        f"left={report['n_answer_cue_left']} → {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
