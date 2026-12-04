"""Generate English traces for the Nemotron RL prompt pool, then translate them.

The pool sizes are the published prompt counts. Each public dataset is larger,
so this job keeps a deterministic sample (seed 42) of that size. DeepSeek-V4.1
Flash writes original_thinking and original_output. Kimi 3.1 translates those
two fields into Vietnamese. The question stays in English.

A finished source sample is reused. A finished generation or translation row
is reused. Rows that fail the same stage twice are left in the error file.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import threading
import time
from pathlib import Path
from queue import Queue
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GEN_MODEL = os.environ.get("NR_GEN_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
MT_MODEL = os.environ.get("NR_MT_MODEL", "nvidia/moonshotai/kimi-k3.1-pro")
GEN_TEMPERATURE = 0.6
GEN_TOP_P = 1.0
SAMPLE_SEED = 42
_STOP = object()

SPECS: tuple[dict[str, Any], ...] = (
    {"source": "nvidia/When2Call", "split": "train", "n": 1498, "subset": "train_sft", "domain": "agent", "data_file": "train/when2call_train_sft.jsonl"},
    {"source": "nvidia/Nemotron-RL-ReasoningGym-v1", "split": "train", "n": 5973, "subset": "train", "domain": "logic", "data_file": "data/train.jsonl"},
    {"source": "nvidia/AceReason-Math", "split": "train", "n": 1987, "subset": "math", "domain": "math", "data_file": "math.jsonl"},
    {"source": "nvidia/Nemotron-RL-instruction_following", "split": "train", "n": 4000, "subset": "instruction_following", "domain": "instruction_following", "data_file": "instruction_following.jsonl"},
    {"source": "nvidia/Nemotron-RL-math-OpenMathReasoning", "split": "train", "n": 2987, "subset": "train", "domain": "math", "data_file": "train.jsonl"},
    {"source": "nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1", "split": "train", "n": 500, "subset": "train", "domain": "agent", "data_file": "train.jsonl"},
    {"source": "nvidia/Nemotron-Agentic-v1", "split": "interactive_agent", "n": 2636, "subset": "interactive_agent", "domain": "agent", "data_file": "data/interactive_agent.jsonl"},
    {"source": "nvidia/Nemotron-RL-coding-competitive_coding", "split": "train", "n": 1993, "subset": "train", "domain": "coding"},
    {"source": "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1", "split": "train", "n": 3500, "subset": "train", "domain": "agent", "data_file": "train.jsonl"},
    {"source": "nvidia/Nemotron-RL-knowledge-mcqa", "split": "train", "n": 5000, "subset": "train", "domain": "knowledge"},
)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    return str(value).strip()


def _render(messages: list[dict[str, Any]], tools: Any = None) -> str:
    blocks: list[str] = []
    if tools:
        blocks.append("Available tools:\n" + json.dumps(tools, ensure_ascii=False))
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        text = _text(message.get("content"))
        if role == "tool":
            name = message.get("name") or message.get("tool_call_id") or "tool"
            blocks.append(f"tool ({name}):\n{text}" if text else f"tool ({name})")
        elif text:
            blocks.append(f"{role}:\n{text}")
    return "\n\n".join(blocks).strip()


def prompt_from_row(source: str, row: dict[str, Any]) -> str:
    """The English prompt the generator should see. Gold answers stay out."""
    if source == "nvidia/Nemotron-Agentic-v1":
        messages = [m for m in (row.get("messages") or []) if isinstance(m, dict)]
        kept: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                kept.append(message)
                continue
            if role == "user":
                kept.append(message)
                break
        return _render(kept, row.get("tools"))
    params = row.get("responses_create_params")
    if isinstance(params, dict):
        messages = params.get("input") or params.get("messages")
        if isinstance(messages, list) and messages:
            return _render(messages, params.get("tools"))
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        trimmed = [m for m in messages if isinstance(m, dict)]
        while trimmed and trimmed[-1].get("role") == "assistant":
            trimmed.pop()
        return _render(trimmed, row.get("tools"))
    for key in ("problem", "question", "prompt"):
        text = _text(row.get(key))
        if text:
            return text
    return ""


def _slug(source: str) -> str:
    return source.split("/")[-1].lower().replace("_", "-")


def make_id(source: str, row: dict[str, Any], prompt: str) -> str:
    slug = _slug(source)
    for key in ("uuid", "hash_id"):
        value = row.get(key)
        if value not in (None, ""):
            return f"{slug}-{value}"
    if source.endswith("instruction_following") and row.get("id") not in (None, ""):
        return f"{slug}-{row['id']}"
    digest = hashlib.sha1(f"{source}\n{prompt}".encode()).hexdigest()[:16]
    traj = row.get("trajectory_id")
    meta = row.get("meta_info") if isinstance(row.get("meta_info"), dict) else row.get("info")
    step = meta.get("step") if isinstance(meta, dict) else None
    if traj is not None:
        return f"{slug}-{traj}-{step}-{digest[:8]}"
    return f"{slug}-{digest}"


def _plain_row(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if hasattr(raw, "keys"):
        return {key: raw[key] for key in raw.keys()}
    raise TypeError(f"unsupported row type {type(raw).__name__}")


def assign_unique_ids(rows: list[dict[str, Any]]) -> None:
    seen: dict[str, int] = {}
    for row in rows:
        base = str(row["id"])
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            row["id"] = f"{base}-{seen[base]}"


def iter_hub_jsonl(repo: str, path: str) -> Iterator[dict[str, Any]]:
    """Stream one JSONL file with the stdlib parser.

    The datasets JSON loader uses ujson, which rejects integers that do not
    fit in 64 bits. Reasoning Gym rows contain those integers.
    """
    import urllib.request

    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    headers = {"User-Agent": "curl/8.7.1"}
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    bad = 0
    with urllib.request.urlopen(request, timeout=300) as response:
        pending = b""
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                if isinstance(row, dict):
                    yield row
        if pending.strip():
            try:
                row = json.loads(pending)
            except json.JSONDecodeError:
                bad += 1
            else:
                if isinstance(row, dict):
                    yield row
    if bad:
        print(f"jsonl skipped {repo}/{path} bad_lines={bad}", flush=True)


def open_stream(spec: dict[str, Any]) -> Any:
    data_file = spec.get("data_file")
    if data_file:
        return iter_hub_jsonl(spec["source"], data_file)
    from datasets import load_dataset

    return load_dataset(spec["source"], split=spec["split"], streaming=True)


def sample_source(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(SAMPLE_SEED)
    want = int(spec["n"])
    kept: list[dict[str, Any]] = []
    seen = 0
    empty = 0
    filled = 0
    for raw in open_stream(spec):
        row = _plain_row(raw)
        prompt = prompt_from_row(spec["source"], row)
        seen += 1
        if not prompt:
            empty += 1
        else:
            item = {
                "id": make_id(spec["source"], row, prompt),
                "question": prompt,
                "source": spec["source"],
                "subset": spec["subset"],
                "category": spec["subset"],
                "domain": spec["domain"],
            }
            filled += 1
            if len(kept) < want:
                kept.append(item)
            else:
                pick = rng.randrange(filled)
                if pick < want:
                    kept[pick] = item
        if seen % 5000 == 0:
            print(
                f"sample {spec['source']} seen={seen} kept={len(kept)} empty={empty}",
                flush=True,
            )
    assign_unique_ids(kept)
    stats = {"seen": seen, "empty": empty, "kept": len(kept), "want": want}
    print(f"sample done {spec['source']} {json.dumps(stats)}", flush=True)
    return kept, stats


def iter_prompts(spec: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield every non-empty prompt. Used when the job keeps a full split."""
    seen = 0
    empty = 0
    used: set[str] = set()
    for raw in open_stream(spec):
        row = _plain_row(raw)
        prompt = prompt_from_row(spec["source"], row)
        seen += 1
        if not prompt:
            empty += 1
        else:
            item_id = make_id(spec["source"], row, prompt)
            if item_id in used:
                item_id = f"{item_id}-{len(used)}"
            used.add(item_id)
            yield {
                "id": item_id,
                "question": prompt,
                "source": spec["source"],
                "subset": spec["subset"],
                "category": spec["subset"],
                "domain": spec["domain"],
            }
        if seen % 5000 == 0:
            print(
                f"scan {spec['source']} seen={seen} kept={seen - empty} empty={empty}",
                flush=True,
            )
    print(
        f"scan done {spec['source']} {json.dumps({'seen': seen, 'empty': empty, 'kept': seen - empty})}",
        flush=True,
    )


def _out_dir() -> Path:
    raw = os.environ.get("NR_OUT", "").strip()
    if not raw:
        raise SystemExit("NR_OUT is required")
    dest = Path(raw)
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield row


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _append(lock: threading.Lock, path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)


def _complete_ids(path: Path, required: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        if all(str(row.get(key) or "").strip() for key in required):
            found[str(row.get("id"))] = row
    return found


def _error_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in _read_jsonl(path):
        item = str(row.get("id") or "")
        if item:
            counts[item] = counts.get(item, 0) + 1
    return counts


def _hf_repo() -> tuple[Any, str] | None:
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        return None
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    user = str((api.whoami() or {}).get("name") or "").strip()
    if not user:
        return None
    return api, f"{user}/{os.environ.get('NR_HF_REPO', 'nemotron-rl-blend-vi').strip()}"


def restore_checkpoints(out: Path) -> None:
    """Pull a previous job's jsonl checkpoint when this container disk is empty."""
    if any(path.is_file() and path.stat().st_size > 0 for path in (out / "generate.jsonl", out / "seeds_meta.json")):
        return
    found = _hf_repo()
    if found is None:
        return
    api, repo = found
    try:
        names = api.list_repo_files(repo, repo_type="dataset")
    except Exception as exc:  # noqa: BLE001
        print(f"HF_RESTORE_SKIP {exc}", flush=True)
        return
    from huggingface_hub import hf_hub_download

    restored = 0
    for name in names:
        if not name.endswith((".jsonl", ".json")):
            continue
        dest = out / name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        hf_hub_download(repo_id=repo, filename=name, repo_type="dataset", local_dir=str(out))
        restored += 1
    print(f"HF_RESTORE {repo} files={restored}", flush=True)


def _sync_files(out: Path) -> None:
    found = _hf_repo()
    if found is None:
        return
    api, repo = found
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    paths = [out / "seeds_meta.json", out / "generate.jsonl", out / "generate.errors.jsonl", out / "translate.jsonl", out / "translate.errors.jsonl", out / "run_summary.json"]
    if os.environ.get("NR_TRANSLATE", "1") == "0":
        paths = [path for path in paths if path.name not in {"translate.jsonl", "translate.errors.jsonl"}]
    if os.environ.get("NR_TAKE_ALL") == "1":
        paths = [path for path in paths if "seeds" not in path.name]
    paths.extend(sorted((out / "seeds").glob("*.jsonl")) if (out / "seeds").is_dir() else [])
    for path in paths:
        if not path.is_file() or path.stat().st_size <= 0:
            continue
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=str(path.relative_to(out)),
            repo_id=repo,
            repo_type="dataset",
        )
    print(f"HF_SYNC {repo}", flush=True)


def _sync_forever(out: Path, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            _sync_files(out)
        except Exception as exc:  # noqa: BLE001 — a missed checkpoint must not stop generation
            print(f"HF_SYNC_ERROR {exc}", flush=True)
        if stop.wait(int(os.environ.get("NR_SYNC_SECONDS", "300"))):
            return


def _clear_download_cache() -> None:
    cache = os.environ.get("HF_HOME", "")
    if cache:
        shutil.rmtree(cache, ignore_errors=True)
        Path(cache).mkdir(parents=True, exist_ok=True)


def load_or_sample(out: Path, spec: dict[str, Any]) -> list[dict[str, Any]]:
    part = out / "seeds" / f"{_slug(spec['source'])}.jsonl"
    if part.is_file() and part.stat().st_size > 0:
        rows = list(_read_jsonl(part))
        print(f"seeds cached {spec['source']} n={len(rows)}", flush=True)
        return rows
    rows, stats = sample_source(spec)
    if not rows:
        raise RuntimeError(f"no prompts sampled from {spec['source']}")
    _write_jsonl(part, rows)
    meta_path = out / "seeds_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
    sources = meta.setdefault("sources", {})
    sources[_slug(spec["source"])] = stats
    meta["seed"] = SAMPLE_SEED
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _clear_download_cache()
    return rows


def _split_generation(completion: Any) -> tuple[str, str]:
    from native_reasoning.eval.parser import split_think_answer

    choice = ((getattr(completion, "raw", None) or {}).get("choices") or [{}])[0]
    message = choice.get("message") or {}
    thinking = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
    output = str(message.get("content") or "").strip()
    calls = message.get("tool_calls") or []
    if calls and not output:
        output = json.dumps(calls, ensure_ascii=False)
    if not thinking or not output:
        split = split_think_answer(getattr(completion, "text", "") or "")
        thinking = thinking or split.thinking.strip()
        output = output or split.answer_span.strip()
    if not thinking or not output:
        raise ValueError("generation did not return reasoning and output")
    if choice.get("finish_reason") == "length":
        raise ValueError("generation hit the token limit")
    return thinking, output


def _clients():
    from native_reasoning.eval.endpoint import OpenAIChatClient, normalize_model_url

    raw = os.environ.get("NR_GEN_URLS", "")
    urls = [part.strip() for part in raw.split(",") if part.strip()]
    if len(urls) < 1:
        raise SystemExit("NR_GEN_URLS is required")
    clients = [
        OpenAIChatClient(normalize_model_url(url), GEN_MODEL, timeout=900, retries=4)
        for url in urls
    ]
    return clients


def _probe(clients: list[Any]) -> None:
    max_tokens = int(os.environ.get("NR_MAX_TOKENS", "16384"))
    for client in clients:
        completion = client.complete(
            [{"role": "user", "content": "What is 15 + 27? Put the final number in the answer."}],
            temperature=0,
            top_p=1,
            max_tokens=min(1024, max_tokens),
            extra={"chat_template_kwargs": {"thinking": True}},
        )
        thinking, output = _split_generation(completion)
        print(
            f"PROBE_OK {client.endpoint.base_url} thinking_chars={len(thinking)} output={output[:80]!r}",
            flush=True,
        )


def run() -> None:
    from native_reasoning.data.l2_synth import _translate_field
    from native_reasoning.data.translate import EndpointTranslator
    from native_reasoning.eval.endpoint import OpenAIChatClient, normalize_model_url

    out = _out_dir()
    translate_enabled = os.environ.get("NR_TRANSLATE", "1") != "0"
    try:
        restore_checkpoints(out)
    except Exception as exc:  # noqa: BLE001
        print(f"HF_RESTORE_SKIP {exc}", flush=True)
    api_key = (
        os.environ.get("NVIDIA_API_KEY")
        or os.environ.get("NGC_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    if not api_key:
        raise SystemExit("missing NVIDIA_API_KEY or NGC_API_KEY for Kimi")
    mt_url = os.environ.get("NR_MT_URL", "https://inference-api.nvidia.com/v1").strip()
    gen_workers = int(os.environ.get("NR_GEN_WORKERS", "64"))
    mt_workers = int(os.environ.get("NR_MT_WORKERS", "8"))
    max_tokens = int(os.environ.get("NR_MAX_TOKENS", "16384"))
    generate_path = out / "generate.jsonl"
    translate_path = out / "translate.jsonl"
    generate_errors = generate_path.with_name("generate.errors.jsonl")
    translate_errors = translate_path.with_name("translate.errors.jsonl")

    clients = _clients()
    _probe(clients)
    translator = None
    if translate_enabled:
        kimi = OpenAIChatClient(
            normalize_model_url(mt_url),
            MT_MODEL,
            api_key=api_key,
            timeout=180,
            retries=4,
        )
        translator = EndpointTranslator(kimi, model=MT_MODEL, temperature=0, max_tokens=8192)
        probe_kimi = OpenAIChatClient(
            normalize_model_url(mt_url),
            MT_MODEL,
            api_key=api_key,
            timeout=40,
            retries=2,
        )
        try:
            probe_vi = _translate_field(
                EndpointTranslator(probe_kimi, model=MT_MODEL, temperature=0, max_tokens=128),
                "The sum is 42.",
                kind="output",
                language="Vietnamese",
                language_code="vi",
                skip_in_language=False,
                audit=True,
            )
            print(f"KIMI_PROBE_OK {probe_vi!r}", flush=True)
        except Exception as exc:  # noqa: BLE001 — generation can start while Kimi is busy
            text = str(exc)
            if "401" in text or "invalid_credential" in text or "403" in text:
                raise
            print(f"KIMI_PROBE_DEFERRED {text[:300]}", flush=True)
    else:
        print("TRANSLATE_OFF generation only", flush=True)
    generated = _complete_ids(generate_path, ("original_thinking", "original_output"))
    translated = _complete_ids(translate_path, ("thinking", "output"))
    gen_fail = _error_counts(generate_errors)
    mt_fail = _error_counts(translate_errors)
    print(
        f"resume generated={len(generated)} translated={len(translated)} "
        f"gen_fail_ids={len(gen_fail)} mt_fail_ids={len(mt_fail)}",
        flush=True,
    )

    gen_q: Queue = Queue(maxsize=512 if os.environ.get("NR_TAKE_ALL") == "1" else 0)
    mt_q: Queue = Queue(maxsize=64)
    lock = threading.Lock()
    counts = {"gen_written": 0, "gen_errors": 0, "mt_written": 0, "mt_errors": 0}
    cursor = {"i": 0}

    def pick_client() -> Any:
        with lock:
            client = clients[cursor["i"] % len(clients)]
            cursor["i"] += 1
            return client

    def generate_one(seed: dict[str, Any]) -> None:
        item_id = str(seed["id"])
        question = str(seed.get("question") or "").strip()
        try:
            if not question:
                raise ValueError("seed row has no question")
            completion = pick_client().complete(
                [{"role": "user", "content": question}],
                temperature=GEN_TEMPERATURE,
                top_p=GEN_TOP_P,
                max_tokens=max_tokens,
                extra={"chat_template_kwargs": {"thinking": True}},
            )
            thinking, output = _split_generation(completion)
            record = {
                "id": item_id,
                "language": "Vietnamese",
                "language_code": "vi",
                "domain": seed.get("domain") or "general",
                "source": seed.get("source"),
                "subset": seed.get("subset"),
                "category": seed.get("category"),
                "question": question,
                "original_question": question,
                "original_thinking": thinking,
                "original_output": output,
                "generator": GEN_MODEL,
                "reasoning_format": "deepseek_v41",
            }
            _append(lock, generate_path, record)
            with lock:
                counts["gen_written"] += 1
                written, errors = counts["gen_written"], counts["gen_errors"]
            print(f"generate written={written} errors={errors} id={item_id}", flush=True)
            if translate_enabled:
                mt_q.put(record)
        except Exception as exc:  # noqa: BLE001 — one bad row must not stop the batch
            _append(lock, generate_errors, {"id": item_id, "error": str(exc), "stage": "generate"})
            with lock:
                counts["gen_errors"] += 1
                written, errors = counts["gen_written"], counts["gen_errors"]
            print(f"generate written={written} errors={errors} id={item_id} err={exc}", flush=True)

    def translate_one(record: dict[str, Any]) -> None:
        item_id = str(record.get("id"))
        last_error = "translation failed"
        for tries in range(1, 7):
            try:
                thinking = _translate_field(
                    translator,
                    str(record.get("original_thinking") or ""),
                    kind="think",
                    language="Vietnamese",
                    language_code="vi",
                    skip_in_language=False,
                    audit=True,
                )
                output = _translate_field(
                    translator,
                    str(record.get("original_output") or ""),
                    kind="output",
                    language="Vietnamese",
                    language_code="vi",
                    skip_in_language=False,
                    audit=True,
                )
                translated_row = dict(record)
                translated_row["thinking"] = thinking
                translated_row["output"] = output
                translated_row["translator"] = MT_MODEL
                _append(lock, translate_path, translated_row)
                with lock:
                    counts["mt_written"] += 1
                    written, errors = counts["mt_written"], counts["mt_errors"]
                print(f"translate written={written} errors={errors} id={item_id}", flush=True)
                return
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                transient = any(token in last_error for token in ("429", "502", "503", "504", "timed out", "Timeout"))
                if transient and tries < 6:
                    print(f"translate retry={tries} id={item_id} err={last_error[:160]}", flush=True)
                    time.sleep(min(15 * tries, 90))
                    continue
                break
        _append(lock, translate_errors, {"id": item_id, "error": last_error, "stage": "translate"})
        with lock:
            counts["mt_errors"] += 1
            written, errors = counts["mt_written"], counts["mt_errors"]
        print(f"translate written={written} errors={errors} id={item_id} err={last_error}", flush=True)

    def gen_worker() -> None:
        while True:
            item = gen_q.get()
            try:
                if item is _STOP:
                    return
                generate_one(item)
            finally:
                gen_q.task_done()

    def mt_worker() -> None:
        while True:
            item = mt_q.get()
            try:
                if item is _STOP:
                    return
                translate_one(item)
            finally:
                mt_q.task_done()

    threads = [threading.Thread(target=gen_worker, name=f"gen-{i}", daemon=True) for i in range(gen_workers)]
    if translate_enabled and mt_workers > 0:
        threads += [threading.Thread(target=mt_worker, name=f"mt-{i}", daemon=True) for i in range(mt_workers)]
    sync_stop = threading.Event()
    sync_thread = threading.Thread(target=_sync_forever, args=(out, sync_stop), name="hf-sync", daemon=True)
    sync_thread.start()
    for thread in threads:
        thread.start()

    if translate_enabled and mt_workers > 0:
        def enqueue_existing() -> None:
            # The translation queue is bounded. Filling it on this thread blocks
            # sampling and generation whenever Kimi is slower than the backlog.
            for row in generated.values():
                if str(row.get("id")) not in translated and mt_fail.get(str(row.get("id")), 0) < 2:
                    mt_q.put(row)

        threading.Thread(target=enqueue_existing, name="mt-backfill", daemon=True).start()

    queued = 0
    chosen = {part.strip() for part in os.environ.get("NR_SOURCES", "").split(",") if part.strip()}
    specs = [spec for spec in SPECS if not chosen or spec["source"] in chosen]
    if chosen and not specs:
        raise SystemExit(f"NR_SOURCES matched nothing: {sorted(chosen)}")
    take_all = os.environ.get("NR_TAKE_ALL") == "1"
    fail_limit = int(os.environ.get("NR_GEN_FAIL_LIMIT", "2"))
    for spec in specs:
        if not take_all:
            try:
                rows = load_or_sample(out, spec)
            except Exception as exc:  # noqa: BLE001 — one dataset must not drop the rest of the pool
                print(f"SOURCE_FAIL {spec['source']} {exc}", flush=True)
                _append(lock, out / "source.errors.jsonl", {"source": spec["source"], "error": str(exc)})
                continue
            try:
                _sync_files(out)
            except Exception as exc:  # noqa: BLE001
                print(f"HF_SYNC_ERROR {exc}", flush=True)
            pending_rows = rows
        else:
            try:
                pending_rows = iter_prompts(spec)
            except Exception as exc:  # noqa: BLE001
                print(f"SOURCE_FAIL {spec['source']} {exc}", flush=True)
                _append(lock, out / "source.errors.jsonl", {"source": spec["source"], "error": str(exc)})
                continue
        for row in pending_rows:
            item_id = str(row["id"])
            if item_id in generated or item_id in translated:
                continue
            if gen_fail.get(item_id, 0) >= fail_limit:
                continue
            gen_q.put(row)
            queued += 1
            if take_all and queued % 5000 == 0:
                print(f"queued {spec['source']} pending_gen={queued}", flush=True)
        print(f"queued {spec['source']} pending_gen={queued}", flush=True)
    print(f"QUEUE_DONE pending_gen={queued}", flush=True)
    for _ in range(gen_workers):
        gen_q.put(_STOP)
    for thread in threads[:gen_workers]:
        thread.join()
    if translate_enabled and mt_workers > 0:
        for _ in range(mt_workers):
            mt_q.put(_STOP)
        for thread in threads[gen_workers:]:
            thread.join()
    summary = {
        "out": str(out),
        "gen_written": counts["gen_written"],
        "gen_errors": counts["gen_errors"],
        "mt_written": counts["mt_written"],
        "mt_errors": counts["mt_errors"],
        "queued": queued,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sync_stop.set()
    try:
        _sync_files(out)
    except Exception as exc:  # noqa: BLE001
        print(f"HF_SYNC_ERROR {exc}", flush=True)
    print("BLEND_DONE " + json.dumps(summary), flush=True)


def _aga_key(mt_url: str) -> str:
    if "10.49.68.191" in mt_url:
        key = (os.environ.get("K3_KEY") or "").strip()
        if not key:
            env_path = ROOT / "secrets" / "aga_k3.env"
            if env_path.is_file():
                for raw in env_path.read_text(encoding="utf-8").splitlines():
                    if raw.startswith("K3_KEY="):
                        key = raw.split("=", 1)[1].strip().strip("'").strip('"')
                        break
        if not key:
            raise SystemExit("missing K3_KEY for the AGA Kimi endpoint")
        return key
    key = (
        os.environ.get("NVIDIA_API_KEY")
        or os.environ.get("NGC_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    if not key:
        raise SystemExit("missing NVIDIA_API_KEY or NGC_API_KEY for Kimi")
    return key


def _pull_generate(out: Path) -> int:
    found = _hf_repo()
    if found is None:
        raise SystemExit("HF_TOKEN is required to read generated traces")
    _api, repo = found
    from huggingface_hub import hf_hub_download

    cache = out / "_hf"
    cache.mkdir(parents=True, exist_ok=True)
    try:
        hf_hub_download(
            repo_id=repo,
            filename="generate.jsonl",
            repo_type="dataset",
            local_dir=str(cache),
            force_download=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"HF_PULL_SKIP {exc}", flush=True)
        return 0
    src = cache / "generate.jsonl"
    if not src.is_file():
        return 0
    shutil.copyfile(src, out / "generate.jsonl")
    return sum(1 for _ in _read_jsonl(out / "generate.jsonl"))


def _upload_translations(out: Path) -> None:
    found = _hf_repo()
    if found is None:
        return
    api, repo = found
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for name in ("translate.jsonl", "translate.errors.jsonl"):
        path = out / name
        if not path.is_file() or path.stat().st_size <= 0:
            continue
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=name,
            repo_id=repo,
            repo_type="dataset",
        )
    print(f"HF_SYNC_MT {repo}", flush=True)


def _pull_existing_translations(out: Path) -> None:
    found = _hf_repo()
    if found is None:
        return
    _api, repo = found
    from huggingface_hub import hf_hub_download

    cache = out / "_hf"
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("translate.jsonl", "translate.errors.jsonl"):
        dest = out / name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        try:
            hf_hub_download(repo_id=repo, filename=name, repo_type="dataset", local_dir=str(cache))
        except Exception as exc:  # noqa: BLE001
            print(f"HF_PULL_SKIP {name} {exc}", flush=True)
            continue
        src = cache / name
        if src.is_file() and src.stat().st_size > 0:
            shutil.copyfile(src, dest)


def translate_only() -> None:
    """Translate original_thinking and original_output with Kimi on AGA.

    The DeepSeek job cannot open 10.49.68.191. This process reads generate.jsonl
    from the checkpoint dataset and writes the Vietnamese fields back.
    """
    from native_reasoning.data.l2_synth import _translate_field
    from native_reasoning.data.translate import EndpointTranslator
    from native_reasoning.eval.endpoint import OpenAIChatClient, normalize_model_url

    out = _out_dir()
    mt_url = os.environ.get("NR_MT_URL", "http://10.49.68.191:30090/v1").strip()
    workers = int(os.environ.get("NR_MT_WORKERS", "16"))
    api_key = _aga_key(mt_url)
    translate_path = out / "translate.jsonl"
    translate_errors = translate_path.with_name("translate.errors.jsonl")
    client = OpenAIChatClient(normalize_model_url(mt_url), MT_MODEL, api_key=api_key, timeout=180, retries=4)
    translator = EndpointTranslator(client, model=MT_MODEL, temperature=0, max_tokens=8192)
    probe = _translate_field(
        EndpointTranslator(
            OpenAIChatClient(normalize_model_url(mt_url), MT_MODEL, api_key=api_key, timeout=40, retries=2),
            model=MT_MODEL,
            temperature=0,
            max_tokens=128,
        ),
        "The sum is 42.",
        kind="output",
        language="Vietnamese",
        language_code="vi",
        skip_in_language=False,
        audit=True,
    )
    print(f"KIMI_PROBE_OK {probe!r} url={mt_url} workers={workers}", flush=True)
    _pull_existing_translations(out)
    lock = threading.Lock()
    counts = {"mt_written": 0, "mt_errors": 0}

    def translate_one(record: dict[str, Any]) -> None:
        item_id = str(record.get("id"))
        last_error = "translation failed"
        for tries in range(1, 7):
            try:
                thinking = _translate_field(
                    translator,
                    str(record.get("original_thinking") or ""),
                    kind="think",
                    language="Vietnamese",
                    language_code="vi",
                    skip_in_language=False,
                    audit=True,
                )
                output = _translate_field(
                    translator,
                    str(record.get("original_output") or ""),
                    kind="output",
                    language="Vietnamese",
                    language_code="vi",
                    skip_in_language=False,
                    audit=True,
                )
                translated_row = dict(record)
                translated_row["thinking"] = thinking
                translated_row["output"] = output
                translated_row["translator"] = MT_MODEL
                _append(lock, translate_path, translated_row)
                with lock:
                    counts["mt_written"] += 1
                    written, errors = counts["mt_written"], counts["mt_errors"]
                print(f"translate written={written} errors={errors} id={item_id}", flush=True)
                return
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                transient = any(token in last_error for token in ("429", "502", "503", "504", "timed out", "Timeout"))
                if transient and tries < 6:
                    print(f"translate retry={tries} id={item_id} err={last_error[:160]}", flush=True)
                    time.sleep(min(15 * tries, 90))
                    continue
                break
        _append(lock, translate_errors, {"id": item_id, "error": last_error, "stage": "translate"})
        with lock:
            counts["mt_errors"] += 1
            written, errors = counts["mt_written"], counts["mt_errors"]
        print(f"translate written={written} errors={errors} id={item_id} err={last_error}", flush=True)

    while True:
        available = _pull_generate(out)
        done = _complete_ids(translate_path, ("thinking", "output"))
        failed = _error_counts(translate_errors)
        transient_marks = ("429", "502", "503", "504", "timed out", "Timeout", "ClientConnector", "Socket is not connected")
        hard_fail: dict[str, int] = {}
        for row in _read_jsonl(translate_errors):
            item = str(row.get("id") or "")
            err = str(row.get("error") or "")
            if not item or any(mark in err for mark in transient_marks):
                continue
            hard_fail[item] = hard_fail.get(item, 0) + 1
        pending = [
            row
            for row in _read_jsonl(out / "generate.jsonl")
            if str(row.get("id")) not in done and hard_fail.get(str(row.get("id")), 0) < 2
        ]
        print(f"mt backlog generated={available} done={len(done)} pending={len(pending)}", flush=True)
        if not pending:
            time.sleep(60)
            continue
        queue: Queue = Queue()
        for row in pending:
            queue.put(row)
        for _ in range(workers):
            queue.put(_STOP)

        def mt_worker() -> None:
            while True:
                item = queue.get()
                try:
                    if item is _STOP:
                        return
                    translate_one(item)
                finally:
                    queue.task_done()

        pool = [threading.Thread(target=mt_worker, name=f"aga-{i}", daemon=True) for i in range(workers)]
        for thread in pool:
            thread.start()
        for thread in pool:
            thread.join()
        try:
            _upload_translations(out)
        except Exception as exc:  # noqa: BLE001
            print(f"HF_SYNC_ERROR {exc}", flush=True)


def _self_test() -> None:
    math = {
        "question": "bare problem",
        "expected_answer": "32",
        "responses_create_params": {"input": [{"role": "user", "content": "Solve and box it.\n\nbare problem"}]},
    }
    assert "Solve and box it." in prompt_from_row("nvidia/Nemotron-RL-math-OpenMathReasoning", math)
    assert "32" not in prompt_from_row("nvidia/Nemotron-RL-math-OpenMathReasoning", math)
    ace = {"problem": "square sides", "answer": "-4"}
    assert prompt_from_row("nvidia/AceReason-Math", ace) == "square sides"
    when = {
        "tools": [{"name": "lookup"}],
        "messages": [
            {"role": "user", "content": "What is trending?"},
            {"role": "assistant", "content": "I cannot answer that."},
        ],
    }
    rendered = prompt_from_row("nvidia/When2Call", when)
    assert "What is trending?" in rendered
    assert "I cannot answer that." not in rendered
    assert "lookup" in rendered
    agent = {
        "reasoning": "gold trace",
        "tools": [{"name": "book"}],
        "messages": [
            {"role": "system", "content": "Follow the policy."},
            {"role": "user", "content": "Change my order."},
            {"role": "assistant", "content": "I booked it."},
            {"role": "tool", "content": "ok"},
        ],
    }
    rendered = prompt_from_row("nvidia/Nemotron-Agentic-v1", agent)
    assert "Follow the policy." in rendered and "Change my order." in rendered
    assert "I booked it." not in rendered and "gold trace" not in rendered and "book" in rendered
    code = {
        "hash_id": "abc",
        "verifier_metadata": {"unit_tests": {"outputs": ["secret-output"]}},
        "responses_create_params": {"input": [{"role": "user", "content": "Write a python solution for the sum."}]},
    }
    rendered = prompt_from_row("nvidia/Nemotron-RL-coding-competitive_coding", code)
    assert "Write a python solution" in rendered and "secret-output" not in rendered
    print("SELF_TEST_OK", flush=True)


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    elif "--translate-only" in sys.argv:
        translate_only()
    else:
        run()
