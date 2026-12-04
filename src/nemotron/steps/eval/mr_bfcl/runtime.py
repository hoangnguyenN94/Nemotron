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

"""Run EvalScope bfcl_v4 against an OpenAI-compatible endpoint.

``overall_acc`` is EvalScope OVERALL. This module does not recompute it.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nemotron.steps.eval.mr_bfcl.protocol import (
    DATASET_URL,
    extract_subset_scores,
    forced_prefix,
    jsonable,
    metrics_have_scores,
    patch_chat_create_kwargs,
    scoring_subsets,
    thinking_extra_body,
)

log = logging.getLogger(__name__)

DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 8192
DEFAULT_TIMEOUT = 600.0
DEFAULT_BATCH_SIZE = 8


@dataclass
class RunConfig:
    model_url: str
    model_name: str | None = None
    api_key: str | None = None
    mode: str = "free"
    language: str = ""
    out: Path | None = None
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout: float = DEFAULT_TIMEOUT
    batch_size: int = DEFAULT_BATCH_SIZE
    limit: int | None = None
    subsets: tuple[str, ...] | None = None
    thinking: bool = True
    thinking_prefix: str | None = None
    dry_run: bool = False


def _as_bool(value: Any, default: bool) -> bool:
    if value in (None, ""):
        return default
    return value not in {False, "false", "0", 0}


def _split_csv(raw: Any) -> tuple[str, ...] | None:
    if raw in (None, "", []):
        return None
    if isinstance(raw, (list, tuple)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    return tuple(part.strip() for part in str(raw).split(",") if part.strip()) or None


def config_from_mapping(cfg: Mapping[str, Any], *, config_path: Path | None = None) -> RunConfig:
    base = config_path.parent if config_path is not None else Path.cwd()
    out_raw = cfg.get("output_dir") or cfg.get("out")
    out = Path(str(out_raw)) if out_raw else None
    if out is not None and not out.is_absolute():
        out = (base / out).resolve()
    model_url = str(cfg.get("model_url") or os.environ.get("EVAL_ENDPOINT_URL") or "")
    model_name = cfg.get("model_name") or os.environ.get("EVAL_MODEL_HANDLE")
    api_key = cfg.get("api_key")
    if not api_key:
        key_name = cfg.get("api_key_name") or os.environ.get("EVAL_API_KEY_NAME")
        if key_name:
            api_key = os.environ.get(str(key_name))
    if not api_key:
        api_key = os.environ.get("OPENAI_API_KEY")
    limit = cfg.get("limit") if cfg.get("limit") not in (None, "") else cfg.get("max_samples")
    return RunConfig(
        model_url=model_url.rstrip("/"),
        model_name=None if model_name in (None, "") else str(model_name),
        api_key=None if not api_key else str(api_key),
        mode=str(cfg.get("mode") or "free"),
        language=str(cfg.get("language") or cfg.get("thinking_language_target") or ""),
        out=out,
        temperature=float(cfg.get("temperature") if cfg.get("temperature") not in (None, "") else DEFAULT_TEMPERATURE),
        top_p=float(cfg.get("top_p") if cfg.get("top_p") not in (None, "") else DEFAULT_TOP_P),
        max_tokens=int(cfg.get("max_tokens") if cfg.get("max_tokens") not in (None, "") else DEFAULT_MAX_TOKENS),
        timeout=float(cfg.get("timeout") if cfg.get("timeout") not in (None, "") else DEFAULT_TIMEOUT),
        batch_size=int(cfg.get("batch_size") or cfg.get("eval_batch_size") or DEFAULT_BATCH_SIZE),
        limit=None if limit in (None, "", 0, "0") else int(limit),
        subsets=_split_csv(cfg.get("subsets")),
        thinking=_as_bool(cfg.get("thinking"), True),
        thinking_prefix=cfg.get("thinking_prefix") or None,
        dry_run=_as_bool(cfg.get("dry_run"), False),
    )


def resolve_prefix(cfg: RunConfig) -> str | None:
    if cfg.mode == "free":
        return None
    if cfg.thinking_prefix:
        return cfg.thinking_prefix.strip()
    return forced_prefix(cfg.language).strip()


def resolve_subsets(cfg: RunConfig, *, serpapi: str) -> tuple[str, ...]:
    if cfg.subsets:
        return cfg.subsets
    return scoring_subsets(include_web_search=bool(serpapi))


def task_config_kwargs(
    cfg: RunConfig,
    *,
    subsets: tuple[str, ...],
    extra_body: dict[str, Any],
    serpapi: str,
    work_dir: Path,
) -> dict[str, Any]:
    extra_params: dict[str, Any] = {
        "underscore_to_dot": True,
        "is_fc_model": True,
    }
    if serpapi:
        extra_params["SERPAPI_API_KEY"] = serpapi
    resume = (work_dir / "predictions").exists()
    return {
        "model": cfg.model_name,
        "api_url": cfg.model_url,
        "api_key": cfg.api_key or "EMPTY",
        "eval_type": "openai_api",
        "datasets": ["bfcl_v4"],
        "eval_batch_size": cfg.batch_size,
        "dataset_args": {
            "bfcl_v4": {
                "subset_list": list(subsets),
                "extra_params": extra_params,
            }
        },
        "generation_config": {
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "max_tokens": cfg.max_tokens,
            "timeout": cfg.timeout,
            "extra_body": extra_body,
        },
        "work_dir": str(work_dir),
        "no_timestamp": True,
        "use_cache": str(work_dir) if resume else None,
        "ignore_errors": True,
        "limit": cfg.limit,
    }


def install_openai_patches(
    *,
    extra_body: dict[str, Any],
    thinking_prefix: str | None,
    max_tokens: int | None,
    top_p: float | None,
) -> None:
    from openai.resources.chat.completions import Completions

    original = Completions.create

    def create(self, *args, **kwargs):
        patched = patch_chat_create_kwargs(
            kwargs,
            extra_body=extra_body,
            thinking_prefix=thinking_prefix,
            max_tokens=max_tokens,
            top_p=top_p,
        )
        return original(self, *args, **patched)

    Completions.create = create  # type: ignore[method-assign]
    try:
        from openai.resources.chat.completions import AsyncCompletions
    except ImportError:
        return
    original_async = AsyncCompletions.create

    async def acreate(self, *args, **kwargs):
        patched = patch_chat_create_kwargs(
            kwargs,
            extra_body=extra_body,
            thinking_prefix=thinking_prefix,
            max_tokens=max_tokens,
            top_p=top_p,
        )
        return await original_async(self, *args, **patched)

    AsyncCompletions.create = acreate  # type: ignore[method-assign]


def write_outputs(
    out: Path,
    *,
    mode: str,
    payload: object,
    subsets: tuple[str, ...],
    dry_run: bool = False,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    if dry_run:
        scores: dict[str, dict[str, float]] = {}
        overall = None
    else:
        raw = jsonable(payload)
        (out / "evalscope_report.json").write_text(
            json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        scores = extract_subset_scores(raw)
        overall = scores.get("OVERALL") or scores.get("overall")
    metrics = {
        "benchmark": "bfcl_v4",
        "dataset": DATASET_URL,
        "mode": mode,
        "subsets": list(subsets),
        "scores": scores,
        "overall_acc": None if overall is None else overall.get("acc"),
        "n": None if overall is None else overall.get("n"),
        "dry_run": dry_run,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metrics


def _check_endpoint(model_url: str) -> None:
    from urllib.request import Request, urlopen

    api_url = model_url.rstrip("/")
    models_url = api_url if api_url.endswith("/models") else f"{api_url}/models"
    try:
        with urlopen(Request(models_url, headers={"User-Agent": "bfcl-v4"}), timeout=15) as resp:
            log.info("BFCL endpoint %s %s", resp.status, resp.read()[:300].decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"endpoint not ready at {models_url}: {type(exc).__name__}: {exc}") from exc


def run_mr_bfcl(cfg: Mapping[str, Any], *, config_path: Path | None = None) -> dict[str, Any]:
    run = config_from_mapping(cfg, config_path=config_path)
    if run.mode not in {"free", "forced"}:
        raise ValueError(f"mode must be free or forced, got {run.mode!r}")
    out = run.out or (Path("output") / "mr_bfcl")
    out.mkdir(parents=True, exist_ok=True)
    serpapi = (os.environ.get("SERPAPI_API_KEY") or "").strip()
    subsets = resolve_subsets(run, serpapi=serpapi)
    prefix = resolve_prefix(run)
    extra_body = thinking_extra_body() if run.thinking else {}
    plan = {
        "benchmark": "bfcl_v4",
        "dataset": DATASET_URL,
        "mode": run.mode,
        "model": run.model_name,
        "model_url": run.model_url,
        "temperature": run.temperature,
        "top_p": run.top_p,
        "max_tokens": run.max_tokens,
        "timeout": run.timeout,
        "batch_size": run.batch_size,
        "thinking": run.thinking,
        "thinking_prefix": prefix,
        "n_subsets": len(subsets),
        "subsets": list(subsets),
        "web_search": any(name.startswith("web_search") for name in subsets),
        "limit": run.limit,
        "overall_acc": None,
        "dry_run": run.dry_run,
    }
    (out / "task.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if run.dry_run:
        metrics = write_outputs(out, mode=run.mode, payload=None, subsets=subsets, dry_run=True)
        metrics.update(
            {
                "temperature": run.temperature,
                "top_p": run.top_p,
                "max_tokens": run.max_tokens,
                "thinking": run.thinking,
                "thinking_prefix": prefix,
                "web_search": plan["web_search"],
            }
        )
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return metrics

    if not run.model_url:
        raise SystemExit("model_url / EVAL_ENDPOINT_URL is required for a live BFCL run")
    if not run.model_name:
        raise SystemExit("model_name / EVAL_MODEL_HANDLE is required for a live BFCL run")
    try:
        from evalscope import TaskConfig, run_task
    except ImportError as exc:
        raise SystemExit("evalscope is required: pip install 'evalscope[bfcl]' soundfile 'bfcl-eval==2026.3.23' 'pyarrow<26'") from exc

    os.environ.setdefault("BFCL_PROJECT_ROOT", str(out))
    _check_endpoint(run.model_url)
    install_openai_patches(
        extra_body=extra_body,
        thinking_prefix=prefix,
        max_tokens=run.max_tokens,
        top_p=run.top_p,
    )
    kwargs = task_config_kwargs(run, subsets=subsets, extra_body=extra_body, serpapi=serpapi, work_dir=out)
    result = run_task(task_cfg=TaskConfig(**kwargs))
    metrics = write_outputs(out, mode=run.mode, payload=result, subsets=subsets)
    if not metrics_have_scores(metrics):
        raise SystemExit("BFCL_NO_SCORES")
    return metrics
