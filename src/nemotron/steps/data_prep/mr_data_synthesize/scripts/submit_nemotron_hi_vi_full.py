#!/usr/bin/env python3
"""Translate every Hindi STEM row whose English prompt and answer were restored.

The job downloads Nemotron-Science-v1 and the Hindi STEM file inside the
cluster, where the two DeepSeek-V4.1-Flash workers are reachable. Math and
code rows are not included: their English prompt and answer are not in the
Hindi file. Checkpoints upload to a private dataset every 1000 rows.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.submit_nemotron_hi_vi_pilot import (  # noqa: E402
    LOCAL_OUT,
    SPEC_DIR,
    build_spec,
    create,
    hf_token,
)

import io
import json
import tarfile
import time

from native_reasoning.eval.lepton import _add_tree, sanitize_job_name, spec_for_disk  # noqa: E402

URLS = ",".join(
    [
        "http://dsv41-flash-2nd-9wb4-0.dsv41-flash-2nd-9wb4-job-svc:8000/v1",
        "http://dsv41-flash-2nd-9wb4-1.dsv41-flash-2nd-9wb4-job-svc:8000/v1",
    ]
)

COMMAND = r"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUTF8=1 PYTHONUNBUFFERED=1
mkdir -p /tmp/nr "$NR_OUT" /tmp/hi-work
printf '%s' "${NR_PAYLOAD:-}${NR_PAYLOAD_1:-}${NR_PAYLOAD_2:-}${NR_PAYLOAD_3:-}${NR_PAYLOAD_4:-}${NR_PAYLOAD_5:-}${NR_PAYLOAD_6:-}${NR_PAYLOAD_7:-}${NR_PAYLOAD_8:-}${NR_PAYLOAD_9:-}${NR_PAYLOAD_10:-}${NR_PAYLOAD_11:-}${NR_PAYLOAD_12:-}${NR_PAYLOAD_13:-}${NR_PAYLOAD_14:-}${NR_PAYLOAD_15:-}${NR_PAYLOAD_16:-}${NR_PAYLOAD_17:-}${NR_PAYLOAD_18:-}${NR_PAYLOAD_19:-}${NR_PAYLOAD_20:-}${NR_PAYLOAD_21:-}${NR_PAYLOAD_22:-}${NR_PAYLOAD_23:-}${NR_PAYLOAD_24:-}${NR_PAYLOAD_25:-}${NR_PAYLOAD_26:-}${NR_PAYLOAD_27:-}${NR_PAYLOAD_28:-}${NR_PAYLOAD_29:-}${NR_PAYLOAD_30:-}${NR_PAYLOAD_31:-}" | base64 -d | tar -xzf - -C /tmp/nr
python3 -m pip install --quiet --disable-pip-version-check 'huggingface_hub>=0.26'
export PYTHONPATH="/tmp/nr${PYTHONPATH:+:$PYTHONPATH}"
echo "JOB=${NR_JOB_NAME} OUT=$NR_OUT MODEL=$NR_MT_MODEL WORKERS=$NR_WORKERS"
echo START
python3 /tmp/nr/scripts/filter_nemotron_multilingual_hi.py --only stem --no-pilot --out /tmp/hi-work --science /tmp/hi-work/MCQ.jsonl
export NR_SEEDS=/tmp/hi-work/hi.jsonl
python3 - <<'PY'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download, whoami
out = Path(os.environ["NR_OUT"])
out.mkdir(parents=True, exist_ok=True)
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
user = str((whoami(token=token) or {}).get("name") or "")
repo = f"{user}/{os.environ.get('NR_HF_NAME', 'nemotron-hi-vi')}"
for name in ("translate.jsonl", "translate.errors.jsonl"):
    path = out / name
    try:
        hf_hub_download(repo_id=repo, filename=name, repo_type="dataset", token=token, local_dir=str(out))
        print(f"HF_RESUME {name} bytes={path.stat().st_size}", flush=True)
    except Exception as exc:
        if name == "translate.jsonl":
            raise SystemExit(f"HF_RESUME_FAIL {name} {type(exc).__name__}: {exc}")
        print(f"HF_RESUME_SKIP {name} {type(exc).__name__}", flush=True)
if not (out / "translate.jsonl").is_file() or (out / "translate.jsonl").stat().st_size < 1000:
    raise SystemExit("HF_RESUME_FAIL translate.jsonl missing")
print("URLS", os.environ.get("NR_MT_URLS", ""), flush=True)
PY
python3 /tmp/nr/scripts/run_nemotron_hi_vi_translate.py
echo HI_VI_FULL_OK
""".strip()


def pack_payload() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        _add_tree(tar, ROOT / "native_reasoning", "native_reasoning")
        for name in ("run_nemotron_hi_vi_translate.py", "filter_nemotron_multilingual_hi.py"):
            tar.add(ROOT / "scripts" / name, arcname=f"scripts/{name}")
    return buf.getvalue()


def main() -> int:
    payload = pack_payload()
    name = sanitize_job_name(f"hi-vi-full-{time.strftime('%H%M%S')}")
    # Reuse the pilot spec builder, then replace the command and full-run env.
    spec = build_spec(name, payload, hf_token())
    spec["container"]["command"] = ["/bin/bash", "-lc", COMMAND]
    spec["envs"] = [env for env in spec["envs"] if env["name"] not in {"NR_SEEDS", "NR_WORKERS"}]
    for env in spec["envs"]:
        if env["name"] == "NR_MT_URLS":
            env["value"] = URLS
    spec["envs"].extend(
        [
            {"name": "NR_SEEDS", "value": "/tmp/hi-work/hi.jsonl"},
            {"name": "NR_WORKERS", "value": "128"},
            {"name": "NR_REVIEWS", "value": "0"},
            {"name": "NR_CHECKPOINT", "value": "1000"},
            {"name": "NR_HF_NAME", "value": "nemotron-hi-vi"},
        ]
    )
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    redacted = spec_for_disk(spec)
    (SPEC_DIR / f"{name}.json").write_text(json.dumps(redacted, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"name": name, "payload_bytes": len(payload), "out": LOCAL_OUT}), flush=True)
    result = create(name, spec)
    result["out"] = LOCAL_OUT
    (SPEC_DIR / "hi-vi-full-last_submit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
