#!/usr/bin/env python3
"""Translate restored English prompt, reasoning, and answer into Vietnamese.

DeepSeek-V4.1-Flash is called with thinking disabled. Each field is audited.
A failed number, LaTeX, option, or length check gets one post-edit call.
Rows that already have all three Vietnamese fields are skipped.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from native_reasoning.data.hi_vi import (  # noqa: E402
    ENDPOINTS,
    MODEL,
    english_ready,
    translate_english_row,
)
from native_reasoning.data.io import read_jsonl
from native_reasoning.data.l2_synth import translation_problems
from native_reasoning.data.translate import EndpointTranslator
from native_reasoning.eval.endpoint import OpenAIChatClient, normalize_model_url
from native_reasoning.eval.textnorm import has_distinctive_vietnamese_diacritics

_TRANSIENT = (
    "429",
    "rate limit",
    "timed out",
    "timeout",
    "connection",
    "errno",
    "503",
    "502",
    "500",
    "504",
)


class RoundRobin:
    def __init__(self, clients: list[OpenAIChatClient]) -> None:
        self.clients = clients
        self._lock = threading.Lock()
        self._next = 0
        self.endpoint = clients[0].endpoint
        self.model_name = clients[0].model_name

    def complete(self, messages, **kwargs):
        with self._lock:
            client = self.clients[self._next % len(self.clients)]
            self._next += 1
        return client.complete(messages, **kwargs)


class ThinkingOff:
    """Force DeepSeek thinking off and refuse a response that still reasoned."""

    def __init__(self, client) -> None:
        self.client = client
        self.endpoint = client.endpoint
        self.model_name = client.model_name

    def complete(self, messages, **kwargs):
        extra = dict(kwargs.get("extra") or {})
        extra["chat_template_kwargs"] = {"thinking": False}
        kwargs["extra"] = extra
        completion = self.client.complete(messages, **kwargs)
        message = {}
        choices = (getattr(completion, "raw", None) or {}).get("choices") or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        if isinstance(reasoning, str) and reasoning.strip():
            raise ValueError("translation returned reasoning_content; thinking is still enabled")
        return completion


def _urls() -> list[str]:
    raw = os.environ.get("NR_MT_URLS", ",".join(ENDPOINTS))
    return [part.strip() for part in raw.split(",") if part.strip()]


def _clients() -> list[OpenAIChatClient]:
    model = os.environ.get("NR_MT_MODEL", MODEL)
    clients = []
    for url in _urls():
        clients.append(
            OpenAIChatClient(
                normalize_model_url(url),
                model,
                api_key=None,
                timeout=600,
                retries=2,
            )
        )
    if not clients:
        raise SystemExit("NR_MT_URLS is empty")
    return clients


def _done(path: Path) -> set[str]:
    found: set[str] = set()
    for row in read_jsonl(path):
        if all(str(row.get(key) or "").strip() for key in ("question", "thinking", "output")):
            found.add(str(row.get("id")))
    return found


def _append(lock: threading.Lock, path: Path, row: dict) -> None:
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)


def _transient(message: str) -> bool:
    text = message.lower()
    if "failed checks" in text or "empty field" in text or "thinking is still enabled" in text:
        return False
    if "missing the english" in text:
        return False
    return any(marker in text for marker in _TRANSIENT)


def _devanagari(text: str) -> int:
    return sum("\u0900" <= char <= "\u097F" for char in text)


def review_row(row: dict) -> dict:
    fields = {}
    for kind, source_key, dest_key in (
        ("question", "original_question", "question"),
        ("think", "original_thinking", "thinking"),
        ("output", "original_output", "output"),
    ):
        source = str(row.get(source_key) or "")
        dest = str(row.get(dest_key) or "")
        fields[kind] = {
            "src_chars": len(source),
            "dst_chars": len(dest),
            "problems": translation_problems(source, dest, min_ratio=0.4 if kind == "think" else None),
            "vi_marks": has_distinctive_vietnamese_diacritics(dest),
            "devanagari": _devanagari(dest),
        }
    return {
        "id": row.get("id"),
        "domain": row.get("domain"),
        "seed_uuid": row.get("seed_uuid"),
        "post_edit": [
            name
            for name, flag in (
                ("question", row.get("post_edit_question")),
                ("think", row.get("post_edit_thinking")),
                ("output", row.get("post_edit_output")),
            )
            if flag
        ],
        "fields": fields,
        "question_head": str(row.get("question") or "")[:180].replace("\n", " "),
        "output_head": str(row.get("output") or "")[:180].replace("\n", " "),
    }


def probe(client: ThinkingOff) -> None:
    completion = client.complete(
        [{"role": "user", "content": "Translate into Vietnamese. Return only the translation.\n\nHello."}],
        temperature=0,
        top_p=1,
        max_tokens=32,
    )
    print(f"PROBE_OK text={completion.text!r}", flush=True)


def translate_one(record: dict, translator: EndpointTranslator) -> dict:
    delay = 20
    while True:
        try:
            return translate_english_row(translator, record)
        except Exception as exc:  # noqa: BLE001 — transient capacity errors stay on this row
            message = str(exc)
            if not _transient(message):
                raise
            print(f"retry {record.get('id')} {message[:180]}", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 120)


def run(seeds: Path, out_dir: Path, workers: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "translate.jsonl"
    errors = out_dir / "translate.errors.jsonl"
    done = _done(dest)
    pending = []
    for record in read_jsonl(seeds):
        if not english_ready(record):
            continue
        if str(record.get("id")) in done:
            continue
        pending.append(record)
    print(f"seeds={sum(1 for _ in read_jsonl(seeds))} pending={len(pending)} workers={workers}", flush=True)
    wrapped = ThinkingOff(RoundRobin(_clients()))
    probe(wrapped)
    translator = EndpointTranslator(
        wrapped,
        model=os.environ.get("NR_MT_MODEL", MODEL),
        temperature=0.0,
        top_p=1.0,
        max_tokens=8192,
        extra={"chat_template_kwargs": {"thinking": False}},
    )
    lock = threading.Lock()
    reviews: list[dict] = []
    written = 0
    failed = 0
    keep_reviews = os.environ.get("NR_REVIEWS", "1") != "0"
    checkpoint_every = int(os.environ.get("NR_CHECKPOINT", "0") or "0")

    def work(record: dict) -> None:
        nonlocal written, failed
        try:
            row = translate_one(record, translator)
        except Exception as exc:  # noqa: BLE001 — one row must not stop the batch
            _append(lock, errors, {"id": record.get("id"), "error": str(exc)})
            with lock:
                failed += 1
            print(f"error {record.get('id')} {exc}", flush=True)
            return
        _append(lock, dest, row)
        item = review_row(row)
        with lock:
            written += 1
            if keep_reviews:
                reviews.append(item)
            current = written
        print("REVIEW " + json.dumps(item, ensure_ascii=False), flush=True)
        if checkpoint_every and current % checkpoint_every == 0:
            print(f"CHECKPOINT written={current} failed={failed}", flush=True)
            upload(out_dir)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, record) for record in pending]
        for future in as_completed(futures):
            future.result()
    summary = {"written": written, "failed": failed, "already": len(done), "reviews": reviews}
    (out_dir / "review.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"TRANSLATE_DONE written={written} failed={failed}", flush=True)
    return summary


def upload(out_dir: Path) -> None:
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        print("HF_UPLOAD_SKIP no token", flush=True)
        return
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("HF_UPLOAD_SKIP huggingface_hub is not installed", flush=True)
        return
    try:
        api = HfApi(token=token)
        user = str((api.whoami() or {}).get("name") or "").strip()
        if not user:
            print("HF_UPLOAD_SKIP no user", flush=True)
            return
        repo = f"{user}/{os.environ.get('NR_HF_NAME', 'nemotron-hi-vi-pilot')}"
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        for path in sorted(out_dir.glob("*")):
            if path.is_file() and path.stat().st_size > 0:
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=path.name,
                    repo_id=repo,
                    repo_type="dataset",
                )
                print(f"HF_UPLOAD {repo}/{path.name}", flush=True)
    except Exception as exc:  # noqa: BLE001 — keep the translation even if the upload fails
        print(f"HF_UPLOAD_FAIL {type(exc).__name__}", flush=True)


def main() -> None:
    seeds = Path(os.environ.get("NR_SEEDS", ROOT / "artifacts/l2_synth/nemotron_multilingual_hi/pilot_30.jsonl"))
    out = Path(os.environ.get("NR_OUT", "/tmp/nemotron_hi_vi"))
    workers = int(os.environ.get("NR_WORKERS", "8"))
    if not seeds.is_file():
        raise SystemExit(f"missing seeds {seeds}")
    run(seeds, out, workers)
    upload(out)


if __name__ == "__main__":
    main()
