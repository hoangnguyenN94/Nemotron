#!/usr/bin/env python3
"""Run the 30-row Hindi English-to-Vietnamese pilot beside DeepSeek-V4.1-Flash.

The two worker DNS names resolve only inside the yo-bom cluster. This job
carries the pilot seeds, translates prompt, reasoning, and answer with
thinking disabled, and uploads the JSONL when HF_TOKEN is set.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("LEPTON_WORKSPACE_ORIGIN_URL", "https://gateway.dgxc-lepton.nvidia.com")

from native_reasoning.data.hi_vi import ENDPOINTS, MODEL  # noqa: E402
from native_reasoning.eval.lepton import _add_tree, sanitize_job_name, spec_for_disk  # noqa: E402

NODE_GROUP = "yo-bom-lepton-001-uxmvjzko"
SHAPE = "my.cpu.large-40gb-mem"
IMAGE = "python:3.11-slim"
QUEUE = "mid-4000"
SEEDS = ROOT / "artifacts" / "l2_synth" / "nemotron_multilingual_hi" / "pilot_30.jsonl"
SPEC_DIR = ROOT / "artifacts" / "lepton"
CHUNK = 100_000
LOCAL_OUT = "/tmp/nemotron_hi_vi"

COMMAND = r"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUTF8=1 PYTHONUNBUFFERED=1
mkdir -p /tmp/nr "$NR_OUT"
printf '%s' "${NR_PAYLOAD:-}${NR_PAYLOAD_1:-}${NR_PAYLOAD_2:-}${NR_PAYLOAD_3:-}${NR_PAYLOAD_4:-}${NR_PAYLOAD_5:-}${NR_PAYLOAD_6:-}${NR_PAYLOAD_7:-}${NR_PAYLOAD_8:-}${NR_PAYLOAD_9:-}${NR_PAYLOAD_10:-}${NR_PAYLOAD_11:-}${NR_PAYLOAD_12:-}${NR_PAYLOAD_13:-}${NR_PAYLOAD_14:-}${NR_PAYLOAD_15:-}${NR_PAYLOAD_16:-}${NR_PAYLOAD_17:-}${NR_PAYLOAD_18:-}${NR_PAYLOAD_19:-}${NR_PAYLOAD_20:-}${NR_PAYLOAD_21:-}${NR_PAYLOAD_22:-}${NR_PAYLOAD_23:-}${NR_PAYLOAD_24:-}${NR_PAYLOAD_25:-}${NR_PAYLOAD_26:-}${NR_PAYLOAD_27:-}${NR_PAYLOAD_28:-}${NR_PAYLOAD_29:-}${NR_PAYLOAD_30:-}${NR_PAYLOAD_31:-}" | base64 -d | tar -xzf - -C /tmp/nr
python3 -m pip install --quiet --disable-pip-version-check 'huggingface_hub>=0.26'
export PYTHONPATH="/tmp/nr${PYTHONPATH:+:$PYTHONPATH}"
echo "JOB=${NR_JOB_NAME} OUT=$NR_OUT MODEL=$NR_MT_MODEL"
echo START
python3 /tmp/nr/scripts/run_nemotron_hi_vi_translate.py
echo HI_VI_PILOT_OK
""".strip()


def hf_token() -> str:
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if token:
        return token
    path = Path.home() / ".cache" / "huggingface" / "token"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                return line.strip()
    return ""


def pack_payload() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        _add_tree(tar, ROOT / "native_reasoning", "native_reasoning")
        script = ROOT / "scripts" / "run_nemotron_hi_vi_translate.py"
        tar.add(script, arcname="scripts/run_nemotron_hi_vi_translate.py")
        tar.add(SEEDS, arcname="seeds/pilot_30.jsonl")
    return buf.getvalue()


def payload_envs(payload: bytes) -> list[dict[str, str]]:
    encoded = base64.b64encode(payload).decode("ascii")
    chunks = [encoded[i : i + CHUNK] for i in range(0, len(encoded), CHUNK)] or [""]
    names = ["NR_PAYLOAD"] + [f"NR_PAYLOAD_{i}" for i in range(1, len(chunks))]
    if len(names) > 32:
        raise SystemExit(f"payload needs {len(names)} chunks")
    return [{"name": name, "value": chunk} for name, chunk in zip(names, chunks)]


def build_spec(name: str, payload: bytes, token: str) -> dict:
    envs = payload_envs(payload) + [
        {"name": "NR_OUT", "value": LOCAL_OUT},
        {"name": "NR_JOB_NAME", "value": name},
        {"name": "NR_SEEDS", "value": "/tmp/nr/seeds/pilot_30.jsonl"},
        {"name": "NR_MT_URLS", "value": ",".join(ENDPOINTS)},
        {"name": "NR_MT_MODEL", "value": MODEL},
        {"name": "NR_WORKERS", "value": "8"},
        {"name": "PYTHONUNBUFFERED", "value": "1"},
    ]
    if token:
        envs.append({"name": "HF_TOKEN", "value": token})
        envs.append({"name": "HUGGING_FACE_HUB_TOKEN", "value": token})
    return {
        "resource_shape": SHAPE,
        "affinity": {"allowed_dedicated_node_groups": [NODE_GROUP]},
        "container": {
            "image": IMAGE,
            "command": ["/bin/bash", "-lc", COMMAND],
        },
        "completions": 1,
        "parallelism": 1,
        "envs": envs,
        "ttl_seconds_after_finished": 259200,
        "log": {"enable_collection": True},
        "queue_config": {
            "priority_class": QUEUE,
            "can_be_preempted": False,
            "can_preempt": False,
        },
    }


def create(name: str, spec: dict) -> dict:
    from leptonai.api.v2.client import APIClient
    from leptonai.api.v2.types.common import Metadata
    from leptonai.api.v2.types.job import LeptonJob, LeptonJobUserSpec

    client = APIClient()
    created = client.job.create(
        LeptonJob(metadata=Metadata(id=name), spec=LeptonJobUserSpec.model_validate(spec))
    )
    meta = created.metadata
    return {
        "name": getattr(meta, "name", name),
        "id": getattr(meta, "id_", None) or getattr(meta, "id", None),
    }


def main() -> int:
    if not SEEDS.is_file():
        raise SystemExit(f"missing {SEEDS}; run scripts/filter_nemotron_multilingual_hi.py first")
    payload = pack_payload()
    name = sanitize_job_name(f"hi-vi-pilot-{time.strftime('%H%M%S')}")
    spec = build_spec(name, payload, hf_token())
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    redacted = spec_for_disk(spec)
    (SPEC_DIR / f"{name}.json").write_text(json.dumps(redacted, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"name": name, "payload_bytes": len(payload), "seeds": SEEDS.stat().st_size}), flush=True)
    result = create(name, spec)
    result["out"] = LOCAL_OUT
    (SPEC_DIR / "hi-vi-pilot-last_submit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
