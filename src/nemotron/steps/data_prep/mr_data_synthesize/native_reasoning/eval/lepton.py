"""Job packaging helpers used by the synthesis submit scripts.

Only the three functions those scripts import are vendored here.
"""

from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path
from typing import Any


def sanitize_job_name(name: str, *, limit: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    if not slug or not slug[0].isalpha():
        slug = "nr-" + slug
    return slug[:limit].rstrip("-") or "nr-eval"


def spec_for_disk(spec: dict[str, Any]) -> dict[str, Any]:
    clone = json.loads(json.dumps(spec))
    for env in clone.get("envs") or []:
        name = str(env.get("name") or "")
        if env.get("value") and name in {
            "NVIDIA_API_KEY",
            "OPENAI_API_KEY",
            "NGC_API_KEY",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "API_KEY",
            "VMLU_USERNAME",
            "VMLU_PASSWORD",
            "VMLU_USER",
        }:
            env["value"] = f"<{name.lower()}:redacted>"
    return clone


def _add_tree(tar: tarfile.TarFile, src: Path, arc: str) -> None:
    if not src.exists():
        return
    for path in sorted(src.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        tar.add(path, arcname=f"{arc}/{path.relative_to(src)}")
