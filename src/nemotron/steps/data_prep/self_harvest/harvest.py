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

"""Self-harvest -> NeMo-RL prompt rows for ``rl/nemo_rl/anchored_rlvr``.

A harvest is the model's own samples per prompt: thinking ON (``trace`` + ``post``) and thinking OFF (``post``),
in the reference format (one JSON record per prompt: ``id``, ``domain``, ``messages``, ``reference``, ``label``
{source, value, span, keep}, ``samples`` [{trace, post, finished}]; a jsonl file or a run dir of
``shards/shard_*.jsonl``).

``import`` mode reproduces the reference implementation's row selection exactly:

1. ON harvest rows of the ``train`` split (id hash) with a verified or majority label, their shortest
   label-matching finished sample as the trace; prompt / trace / reply length filters (6,000 / 32,000 / 6,000
   characters); labelled rows only; trace ≤ ``max_trace_chars``.
2. ``L_off = 1 + mean(tokens of trace + post, + 1 for the end of turn)`` over the prompt's finished OFF samples;
   rows without one are dropped.
3. ``g`` = share of the prompt's OFF samples that score correct (unfinished = wrong); 1 for prompts without OFF
   samples.
4. Stage 2 only: rows with ``g < solved_at`` (0.5) repeated to ~``hard_share`` (0.3) of the rows:
   ``round(hard_share / (1 - hard_share) * (N - H) / H)`` copies in all.
5. One shuffle with ``random.Random(seed)``.

``generate`` mode is an offline-vLLM harvester for new prompt sets (see ``generate``): sharded by id hash,
resumable, labelled as the reference harvester does (``labels.py``).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.scoring import reply_ids, score

LABEL_SOURCES = ("verified", "majority")


def read_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Records of a jsonl file, or of a harvest run dir's shards (first record per id; a torn line ends a file)."""
    path = Path(path)
    files = sorted((path / "shards").glob("shard_*.jsonl")) if path.is_dir() else [path]
    seen = set()
    for file in files:
        with open(file) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    break  # a shard's torn last line while its writer is running
                if r["id"] not in seen:
                    seen.add(r["id"])
                    yield r


def split_of(prompt_id: str, val: float = 0.1, test: float = 0.1) -> str:
    """ "train", "val" or "test" from the prompt id alone (the same hash split as the reference implementation)."""
    u = int(hashlib.sha256(prompt_id.encode()).hexdigest()[:12], 16) / 16**12
    if u < test:
        return "test"
    return "val" if u < test + val else "train"


def load_rows(path: str | Path, split: str, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Labelled rows use their shortest label-matching sample; chat rows their shortest finished one."""
    rows, skipped = [], {"unlabeled": 0, "no_sample": 0, "too_long": 0}
    for r in read_records(path):
        if split_of(r["id"]) != split:
            continue
        chat = r.get("reference") is None
        label = r.get("label") or {}
        if not chat and (label.get("source") not in LABEL_SOURCES or not label.get("value")):
            skipped["unlabeled"] += 1
            continue
        idx = range(len(r["samples"])) if chat else (label.get("keep") or [])
        samples = [r["samples"][k] for k in idx if r["samples"][k].get("finished") and r["samples"][k].get("post")]
        if not samples:
            skipped["no_sample"] += 1
            continue
        s = min(samples, key=lambda x: len(x["trace"]))
        if (
            len(r["messages"][-1]["content"]) > cfg["max_prompt_chars"]
            or len(s["trace"]) > cfg["max_trace_chars"]
            or len(s["post"]) > cfg["max_response_chars"]
        ):
            skipped["too_long"] += 1
            continue
        rows.append(
            dict(
                id=r["id"],
                domain=r["domain"],
                messages=r["messages"],
                thinking=s["trace"],
                response=s["post"],
                label=None if chat else label["value"],
            )
        )
        if r.get("tools"):  # tool-use rows: the tool list is part of the prompt
            rows[-1]["tools"] = r["tools"]
    return rows, skipped


def reference_label(rec: dict[str, Any]) -> str | None:
    """Reference-mode label of a record: its verified label (the reference in the scorer's form), else the reference.

    A structured reference (dict / list) is written as JSON; a bare ``"key": value`` fragment is wrapped in braces
    when that makes it a JSON object (the form the scorer reads from a reply)."""
    label = rec.get("label") or {}
    if label.get("source") == "verified" and label.get("value"):
        return str(label["value"])
    ref = rec.get("reference")
    if ref is None:
        return None
    if not isinstance(ref, str):
        return json.dumps(ref, ensure_ascii=False)
    try:
        json.loads(ref)
    except ValueError:
        try:
            json.loads("{" + ref + "}")
            return "{" + ref + "}"
        except ValueError:
            pass
    return ref


def load_reference_rows(path: str | Path, split: str, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict]:
    """Every record of the split with a reference, labelled by ``reference_label``; the trace is its
    shortest label-matching finished ON sample when it has one (Stage 2 does not read it), else empty."""
    rows, skipped = [], {"no_reference": 0, "too_long": 0}
    for r in read_records(path):
        if split_of(r["id"]) != split:
            continue
        value = reference_label(r)
        if not value:
            skipped["no_reference"] += 1
            continue
        if len(r["messages"][-1]["content"] or "") > cfg["max_prompt_chars"]:
            skipped["too_long"] += 1
            continue
        keep = (r.get("label") or {}).get("keep") or []
        samples = [r["samples"][k] for k in keep if r["samples"][k].get("finished") and r["samples"][k].get("post")]
        trace = min((s["trace"] for s in samples), key=len) if samples else ""
        rows.append(dict(id=r["id"], domain=r["domain"], messages=r["messages"], thinking=trace, response="",
                         label=value))  # fmt: skip
        if r.get("tools"):
            rows[-1]["tools"] = r["tools"]
    return rows, skipped


def off_lengths(path: str | Path, count_tokens: Callable[[str], int], ids: set[str]) -> dict[str, float]:
    """Per prompt, ``1 + mean(tokens(trace + post) + 1)`` over its finished OFF samples with a reply."""
    out = {}
    for rec in read_records(path):
        if rec["id"] not in ids:
            continue
        lens = [count_tokens((s.get("trace") or "") + (s.get("post") or "")) + 1
                for s in rec["samples"] if s.get("finished") and s.get("post")]  # fmt: skip
        if lens:
            out[rec["id"]] = 1.0 + sum(lens) / len(lens)
    return out


def off_solve_rates(path: str | Path, rows: list[dict[str, Any]]) -> dict[str, float]:
    """Per prompt, the share of its OFF samples that score correct (unfinished samples count as wrong)."""
    by_id = {r["id"]: r for r in rows}
    out = {}
    for rec in read_records(path):
        r = by_id.get(rec["id"])
        if r is None or not rec["samples"]:
            continue
        ok = [float((score(r, s["post"]) or {"acc": 0})["acc"]) if s.get("finished") and s.get("post") else 0.0
              for s in rec["samples"]]  # fmt: skip
        out[r["id"]] = sum(ok) / len(ok)
    return out


def repeat_hard(rows: list[dict[str, Any]], solved_at: float = 0.5, hard_share: float = 0.3) -> tuple[list, int]:
    """Rows with ``g < solved_at`` repeated to ~``hard_share`` of the rows; returns (rows, copies of each hard row)."""
    hard = [r for r in rows if r["g"] < solved_at]
    if not hard or not hard_share:
        return rows, 1
    times = round(hard_share / (1 - hard_share) * (len(rows) - len(hard)) / len(hard))
    return rows + hard * max(0, times - 1), max(1, times)


def to_record(row: dict[str, Any]) -> dict[str, Any]:
    """A NeMo-RL row (``ResponseDataset`` keeps every column when ``messages`` is present).

    Every row has the same columns. Tool-use rows (a tool list, or tool calls / results in the conversation) also
    carry the full conversation and tools as one JSON string, ``chat_json`` (``processor.chat_of`` renders it);
    ``messages`` stays role + content."""
    full = row.get("tools") or any(m.get("tool_calls") or m["role"] == "tool" for m in row["messages"])
    return {
        "chat_json": json.dumps({"messages": row["messages"], "tools": row.get("tools")}, ensure_ascii=False)
        if full
        else "",
        "messages": [{"role": m["role"], "content": m.get("content") or ""} for m in row["messages"]],
        "id": row["id"],
        "label": row["label"],
        "domain": row.get("domain", ""),
        "L_off": float(row["L_off"]),
        "g": float(row["g"]),
        "trace": row["thinking"],
    }


def import_rows(
    harvest: str | Path,
    off_harvest: str | Path,
    count_tokens: Callable[[str], int],
    *,
    stage: int,
    seed: int = 0,
    max_prompt_chars: int = 6000,
    max_trace_chars: int = 32000,
    max_response_chars: int = 6000,
    rl_max_trace_chars: int = 32000,
    solved_at: float = 0.5,
    hard_share: float = 0.3,
    labels: str = "harvest",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The stage's training rows and a summary (see the module docstring for the exact selection)."""
    cfg = dict(
        max_prompt_chars=max_prompt_chars, max_trace_chars=max_trace_chars, max_response_chars=max_response_chars
    )
    if labels == "reference":  # every prompt, reference labels, the same rows for every model
        rows, skipped = load_reference_rows(harvest, "train", cfg)
        target = off_lengths(off_harvest, count_tokens, {r["id"] for r in rows})
        by_domain: dict[str, list[float]] = {}
        for r in rows:
            if r["id"] in target:
                by_domain.setdefault(r["domain"], []).append(target[r["id"]])
        everything = sorted(target.values())
        median = {d: sorted(v)[len(v) // 2] for d, v in by_domain.items()}
        # a prompt with no finished OFF sample takes its domain's median L_off (its g is 0: unfinished = wrong)
        rows = [dict(r, L_off=target.get(r["id"], median.get(r["domain"], everything[len(everything) // 2])))
                for r in rows]  # fmt: skip
        skipped["no_off_sample_median_L_off"] = sum(r["id"] not in target for r in rows)
    elif labels == "harvest":
        rows, skipped = load_rows(harvest, "train", cfg)
        rows = [r for r in rows if r["label"] is not None]
        rows = [r for r in rows if len(r["thinking"]) <= rl_max_trace_chars]
        target = off_lengths(off_harvest, count_tokens, {r["id"] for r in rows})
        rows = [dict(r, L_off=target[r["id"]]) for r in rows if r["id"] in target]
    else:
        raise ValueError(f"labels must be harvest or reference, got {labels!r}")
    rates = off_solve_rates(off_harvest, rows)
    rows = [dict(r, g=rates.get(r["id"], 1.0)) for r in rows]
    unique = len(rows)
    times = 1
    if stage == 2:
        rows, times = repeat_hard(rows, solved_at, hard_share)
    random.Random(seed).shuffle(rows)
    if not rows:
        raise RuntimeError("no checkable rows")
    hard = sum(r["g"] < solved_at for r in rows)
    summary = dict(
        stage=stage,
        labels=labels,
        rows=len(rows),
        unique_rows=unique,
        skipped=skipped,
        off_found=len(target),
        hard_rows=hard,
        hard_copies=times,
        hard_share=hard / len(rows),
        L_off_mean=sum(r["L_off"] for r in rows) / len(rows),
        g_mean=sum(r["g"] for r in rows) / len(rows),
    )
    return rows, summary


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(to_record(row)) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------------------
# generate mode
# ---------------------------------------------------------------------------


def shard_of(prompt_id: str, num_shards: int) -> int:
    """The shard (0 .. num_shards - 1) a prompt belongs to, from its id alone."""
    return int(hashlib.sha1(prompt_id.encode()).hexdigest(), 16) % num_shards


def prompt_seed(prompt_id: str, base: int) -> int:
    """Per-prompt sampling seed: a resumed or re-sharded run samples a prompt the same way."""
    return (int(hashlib.md5(prompt_id.encode()).hexdigest()[:8], 16) + base) % (2**31)


def sample_record(
    gen: list[int], decode: Callable[[list[int]], str], *, thinking: bool, close_id: int, eot_id: int,
    finish_reason: str | None,
) -> dict[str, Any]:  # fmt: skip
    """One generation -> {trace, post, finished, tokens, finish_reason}. ``finished``: stopped at the end of turn, with
    the thinking closed (ON)."""
    if thinking:
        cut = gen.index(close_id) if close_id in gen else len(gen)
        trace = decode(gen[:cut])
    else:
        trace = ""
    reply, closed = reply_ids(gen, thinking=thinking, close_id=close_id, eot_id=eot_id)
    post = decode(reply) if reply is not None else ""
    return {"trace": trace, "post": post, "finished": bool(finish_reason == "stop" and closed), "tokens": len(gen),
            "finish_reason": finish_reason}  # fmt: skip


def harvest_record(prompt: dict[str, Any], samples: list[dict[str, Any]], min_agreement: float) -> dict[str, Any]:
    """A harvest record: the prompt, its samples (with their final answers) and its label (``label_samples``)."""
    from nemotron.steps.data_prep.self_harvest.labels import final_of, label_samples

    out = []
    for s in samples:
        final = final_of(s)
        out.append({**s, "final": final and final.value, "final_span": final and final.span,
                    "final_kind": final and final.kind})  # fmt: skip
    label = label_samples(prompt.get("reference"), samples, min_agreement)
    return {**prompt, "samples": out, "label": label.to_dict()}


def _resume(path: Path) -> set[str]:
    """Ids already in a shard file; a torn last line (killed writer) is dropped so appends stay valid."""
    if not path.exists():
        return set()
    recs = []
    with open(path) as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                break
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return {r["id"] for r in recs}


def _record_settings(run_dir: Path, settings: dict[str, Any]) -> None:
    """``settings.json`` of a harvest run dir; a resumed or parallel shard must use the same settings."""
    path = run_dir / "settings.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != settings:
            keys = sorted(k for k in set(old) | set(settings) if old.get(k) != settings.get(k))
            diff = {k: (old.get(k), settings.get(k)) for k in keys}
            raise ValueError(f"{run_dir} was harvested with other settings: {diff}")
        return
    tmp = path.with_suffix(f".tmp{hashlib.sha1(json.dumps(settings).encode()).hexdigest()[:8]}")
    tmp.write_text(json.dumps(settings, indent=2))
    tmp.replace(path)


def generate(
    prompts: str | Path,
    out_dir: str | Path,
    *,
    model: str,
    family: str,
    revision: str | None = None,
    samples: int = 4,
    off_samples: int | None = None,
    max_on_tokens: int = 16384,
    max_off_tokens: int = 4096,
    temperature: float = 1.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    seed: int = 0,
    min_agreement: float = 0.75,
    shard: int = 0,
    num_shards: int = 1,
    chunk_size: int = 256,
) -> dict[str, str]:
    """Offline-vLLM harvester: ``samples`` thinking-ON and ``off_samples`` (default ``samples``) thinking-OFF replies
    per prompt, labelled per prompt.

    Input: a jsonl of ``{id, domain, messages, reference[, tools]}`` (``data_prep/prompt_pool``). Output: run dirs
    ``<out_dir>/on`` and ``<out_dir>/off``, each with ``settings.json`` and ``shards/shard_XX.jsonl`` (this job's shard
    of the prompts by id hash), readable by import mode once every shard has finished. Resumable: ids already in the
    shard file are skipped. Labels follow ``labels.label_samples``."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.processor import prompt_ids, show_tokens, special_ids
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import render_kwargs

    if not 0 <= shard < num_shards:
        raise ValueError(f"shard must be in [0, {num_shards}), got {shard}")
    recs = [r for r in read_records(prompts) if shard_of(r["id"], num_shards) == shard]
    out = Path(out_dir)
    plan = []
    n_of = {"on": samples, "off": samples if off_samples is None else off_samples}
    for mode, thinking, cap in (("on", True, max_on_tokens), ("off", False, max_off_tokens)):
        run_dir = out / mode
        (run_dir / "shards").mkdir(parents=True, exist_ok=True)
        _record_settings(run_dir, dict(mode=mode, thinking=thinking, model=model, revision=revision, family=family,
                                       samples=n_of[mode], max_tokens=cap, temperature=temperature, top_p=top_p,
                                       seed=seed, min_agreement=min_agreement, num_shards=num_shards))  # fmt: skip
        path = run_dir / "shards" / f"shard_{shard:02d}.jsonl"
        done = _resume(path)
        plan.append((mode, thinking, cap, path, [r for r in recs if r["id"] not in done]))
        print(f"{mode} shard {shard}/{num_shards}: {len(recs)} prompts, {len(done)} done", flush=True)
    paths = {mode: str(out / mode) for mode, *_ in plan}
    if not any(todo for *_, todo in plan):
        return paths

    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    if any(r.get("tools") for r in recs):
        show_tokens(tok, family)  # tool-call tokens stay in the decoded reply, where the scorer parses them
    close_id, eot_id = special_ids(tok, family)
    llm = LLM(model=model, revision=revision, tensor_parallel_size=tensor_parallel_size, seed=seed)

    def decode(ids: list[int]) -> str:
        return tok.decode(ids, skip_special_tokens=True)

    for mode, thinking, cap, path, todo in plan:
        with open(path, "a") as f:
            for start in range(0, len(todo), chunk_size):
                chunk = todo[start : start + chunk_size]
                inputs, params = [], []
                for r in chunk:
                    messages, extra = render_kwargs(r)
                    inputs.append({"prompt_token_ids": prompt_ids(tok, messages, thinking=thinking, family=family,
                                                                  tools=extra.get("tools"))})  # fmt: skip
                    params.append(
                        SamplingParams(
                            n=n_of[mode],
                            temperature=temperature,
                            top_p=top_p,
                            max_tokens=cap,
                            stop_token_ids=[eot_id],
                            seed=prompt_seed(r["id"], seed),
                        )
                    )
                for r, res in zip(chunk, llm.generate(inputs, params, use_tqdm=False)):
                    outs = [
                        sample_record(
                            list(o.token_ids),
                            decode,
                            thinking=thinking,
                            close_id=close_id,
                            eot_id=eot_id,
                            finish_reason=o.finish_reason,
                        )
                        for o in res.outputs
                    ]
                    f.write(json.dumps(harvest_record(r, outs, min_agreement)) + "\n")
                f.flush()
                os.fsync(f.fileno())
                print(f"{mode} shard {shard}: {start + len(chunk)}/{len(todo)}", flush=True)
    return paths
