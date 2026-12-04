#!/usr/bin/env python3
"""Submit the Nemotron RL blend trace job next to the DeepSeek servers.

Generation uses the two in-cluster DeepSeek-V4.1-Flash workers. Translation
uses Kimi 3.1 on inference-api. Results go to lustre when that mount is
accepted on this node group.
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

from native_reasoning.eval.lepton import _add_tree, sanitize_job_name, spec_for_disk  # noqa: E402

NODE_GROUP = "yo-bom-lepton-001-uxmvjzko"
SHAPE = "my.cpu.large-40gb-mem"
IMAGE = "python:3.11-slim"
QUEUE = "mid-4000"
REMOTE_OUT = "/mnt/lustre-shared/hoannguyen/native-reasoning/artifacts/l2_synth/nemotron_rl_blend_vi"
LOCAL_OUT = "/tmp/nemotron_rl_blend_vi"
GEN_URLS = ",".join(
    [
        "http://dsv41-flash-2nd-zcxc-0.dsv41-flash-2nd-zcxc-job-svc:8000/v1",
        "http://dsv41-flash-2nd-zcxc-1.dsv41-flash-2nd-zcxc-job-svc:8000/v1",
    ]
)
MT_URL = "http://10.49.68.191:30090/v1"
MT_MODEL = "kimi-k3.1-pro"
CHUNK = 100_000
SPEC_DIR = ROOT / "artifacts" / "lepton"

COMMAND = r"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUTF8=1 PYTHONUNBUFFERED=1
export HF_HOME=/tmp/hf-cache
export HF_HUB_CACHE=/tmp/hf-cache/hub
export HUGGINGFACE_HUB_CACHE=/tmp/hf-cache/hub
export HF_DATASETS_CACHE=/tmp/hf-cache/datasets
mkdir -p /tmp/nr "$HF_HOME" "$NR_OUT"
printf '%s' "${NR_PAYLOAD:-}${NR_PAYLOAD_1:-}${NR_PAYLOAD_2:-}${NR_PAYLOAD_3:-}${NR_PAYLOAD_4:-}${NR_PAYLOAD_5:-}${NR_PAYLOAD_6:-}${NR_PAYLOAD_7:-}" | base64 -d | tar -xzf - -C /tmp/nr
python3 -m pip install --quiet --disable-pip-version-check 'datasets>=3.0' 'pyarrow>=15' huggingface_hub
export PYTHONPATH="/tmp/nr${PYTHONPATH:+:$PYTHONPATH}"
echo "JOB=${NR_JOB_NAME} OUT=$NR_OUT GEN=$NR_GEN_MODEL TRANSLATE=off"
test -n "${NVIDIA_API_KEY:-}"
python3 /tmp/nr/scripts/run_nemotron_rl_blend_vi.py
echo BLEND_JOB_OK
""".strip()


def load_named(path: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    if not path.is_file():
        return found
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        found[key.strip()] = value.strip().strip("'").strip('"')
    return found


def pack_payload() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        _add_tree(tar, ROOT / "native_reasoning", "native_reasoning")
        script = ROOT / "scripts" / "run_nemotron_rl_blend_vi.py"
        tar.add(script, arcname="scripts/run_nemotron_rl_blend_vi.py")
    return buf.getvalue()


def payload_envs(payload: bytes) -> list[dict[str, str]]:
    b64 = base64.b64encode(payload).decode("ascii")
    chunks = [b64[i : i + CHUNK] for i in range(0, len(b64), CHUNK)] or [""]
    names = ["NR_PAYLOAD"] + [f"NR_PAYLOAD_{i}" for i in range(1, len(chunks))]
    if len(names) > 8:
        raise SystemExit(f"payload needs {len(names)} chunks; raise the shell slots")
    return [{"name": name, "value": chunk} for name, chunk in zip(names, chunks)]


def build_spec(
    *,
    name: str,
    out: str,
    payload: bytes,
    api_key: str,
    hf_token: str,
    mount: bool,
    workers: str = "64",
    max_tokens: str = "32768",
    extra_envs: list[dict[str, str]] | None = None,
) -> dict:
    envs = payload_envs(payload) + [
        {"name": "NR_OUT", "value": out},
        {"name": "NR_JOB_NAME", "value": name},
        {"name": "NR_GEN_URLS", "value": GEN_URLS},
        {"name": "NR_GEN_MODEL", "value": "deepseek-ai/DeepSeek-V4.1-Flash"},
        {"name": "NR_MT_URL", "value": MT_URL},
        {"name": "NR_MT_MODEL", "value": MT_MODEL},
        {"name": "NR_GEN_WORKERS", "value": workers},
        {"name": "NR_MT_WORKERS", "value": "0"},
        {"name": "NR_TRANSLATE", "value": "0"},
        {"name": "NR_MAX_TOKENS", "value": max_tokens},
        {"name": "NR_GEN_FAIL_LIMIT", "value": "3"},
        {"name": "NGC_API_KEY", "value": api_key},
        {"name": "NVIDIA_API_KEY", "value": api_key},
        {"name": "PYTHONUNBUFFERED", "value": "1"},
    ]
    envs.extend(extra_envs or [])
    if hf_token:
        envs.append({"name": "HF_TOKEN", "value": hf_token})
        envs.append({"name": "HUGGING_FACE_HUB_TOKEN", "value": hf_token})
    spec: dict = {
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
    if mount:
        spec["mounts"] = [
            {
                "path": "/sovereign-ai-playbook",
                "mount_path": "/mnt/lustre-shared",
                "from": "node-nfs:amlfs",
            }
        ]
    return spec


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
    integrate = load_named(ROOT / "secrets" / "nvidia_integrate.env")
    aga = load_named(ROOT / "secrets" / "aga_k3.env")
    api_key = integrate.get("NVIDIA_API_KEY", "").strip()
    aga_key = aga.get("K3_KEY", "").strip()
    if not api_key:
        raise SystemExit("secrets/nvidia_integrate.env is missing NVIDIA_API_KEY for Kimi")
    if not aga_key:
        raise SystemExit("secrets/aga_k3.env is missing K3_KEY")
    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    payload = pack_payload()
    prefix = os.environ.get("NR_SUBMIT_NAME", "nrrl-blend-vi")
    out = os.environ.get("NR_SUBMIT_OUT", LOCAL_OUT)
    workers = os.environ.get("NR_SUBMIT_WORKERS", "64")
    max_tokens = os.environ.get("NR_SUBMIT_MAX_TOKENS", "32768")
    extra_envs: list[dict[str, str]] = []
    sources = os.environ.get("NR_SUBMIT_SOURCES", "").strip()
    hf_repo = os.environ.get("NR_SUBMIT_HF", "").strip()
    if sources:
        extra_envs.append({"name": "NR_SOURCES", "value": sources})
    if os.environ.get("NR_SUBMIT_TAKE_ALL") == "1":
        extra_envs.append({"name": "NR_TAKE_ALL", "value": "1"})
    if hf_repo:
        extra_envs.append({"name": "NR_HF_REPO", "value": hf_repo})
    name = sanitize_job_name(f"{prefix}-{time.strftime('%H%M%S')}")
    # yo-bom does not have the amlfs volume, so the job disk is local and the
    # runner copies checkpoints to a private Hugging Face dataset.
    spec = build_spec(
        name=name,
        out=out,
        payload=payload,
        api_key=api_key,
        hf_token=hf_token,
        mount=False,
        workers=workers,
        max_tokens=max_tokens,
        extra_envs=extra_envs,
    )
    spec["envs"].append({"name": "K3_KEY", "value": aga_key})
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    redacted = spec_for_disk(spec)
    for env in redacted.get("envs") or []:
        env_name = str(env.get("name") or "")
        if env.get("value") and any(part in env_name for part in ("KEY", "TOKEN", "SECRET")):
            env["value"] = f"<{env_name.lower()}:redacted>"
    (SPEC_DIR / f"{name}.json").write_text(
        json.dumps(redacted, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"name": name, "out": out, "payload_bytes": len(payload), "mount": False, "workers": workers}), flush=True)
    result = create(name, spec)
    result["out"] = out
    result["mount"] = False
    (SPEC_DIR / "nrrl-blend-vi-last_submit.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
