# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Access to the reference implementation for the parity tests (read only, never modified).

The reference tree also ships a ``nemotron`` package, so it is never imported into the test process:

- torch-only modules (``rl/objectives.py``) and single functions (``dense_term``) load by file path / AST;
- everything that imports the reference package runs in a subprocess whose ``sys.path`` starts with the
  reference ``src`` (``run_reference``). ``ANCHORED_REFERENCE_PYTHON`` picks that interpreter (default: this one), so
  the scorer parity can use one that has lm-eval / langdetect / immutabledict for the IFEval cases.

The reference tree is not distributed with this repository. Point ``ANCHORED_REFERENCE_SRC`` at its ``src``
directory to run the parity tests; they skip when it is unset or missing.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[5]
STEP_DIR = REPO / "src" / "nemotron" / "steps" / "rl" / "nemo_rl" / "anchored_rlvr"
SCORING_PY = STEP_DIR / "plugin" / "scoring.py"
_REFERENCE_ENV = os.environ.get("ANCHORED_REFERENCE_SRC")
REFERENCE_SRC = Path(_REFERENCE_ENV) if _REFERENCE_ENV else None
RECIPES = REFERENCE_SRC / "nemotron" / "recipes" if REFERENCE_SRC else None
OBJECTIVES_PY = RECIPES / "latent_parallel" / "rl" / "objectives.py" if RECIPES else None
TRAIN_PY = RECIPES / "latent_parallel" / "rl" / "train.py" if RECIPES else None
REFERENCE_PYTHON = os.environ.get("ANCHORED_REFERENCE_PYTHON", sys.executable)

needs_reference = pytest.mark.skipif(
    OBJECTIVES_PY is None or not OBJECTIVES_PY.exists(),
    reason="reference tree not found (set ANCHORED_REFERENCE_SRC)" if REFERENCE_SRC is None
    else f"reference tree not found at {REFERENCE_SRC}",
)


def load_by_path(name: str, path: Path) -> ModuleType:
    """Import a standalone module from a file (registered under ``name``, outside the ``nemotron`` namespace)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in the reference tree
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = dont_write
    return module


def reference_objectives() -> ModuleType:
    return load_by_path("_anchored_ref_objectives", OBJECTIVES_PY)


def reference_function(path: Path, name: str, namespace: dict[str, Any]) -> Any:
    """One top-level function of a reference file, compiled alone into ``namespace`` (no module imports run)."""
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def run_reference(script: str, payload: Any, timeout: int = 600) -> Any:
    """Run ``script`` in a subprocess with the reference ``src`` first on ``sys.path``; it reads the JSON payload
    from stdin as ``payload`` and must assign its JSON-serialisable result to ``result``."""
    prelude = f"import json, sys\nsys.path.insert(0, {str(REFERENCE_SRC)!r})\npayload = json.loads(sys.stdin.read())\n"
    code = prelude + script + "\nsys.stdout.write('\\n@@RESULT@@' + json.dumps(result))\n"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")  # reference tree: read only
    proc = subprocess.run(
        ["nice", REFERENCE_PYTHON, "-c", code],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=str(REFERENCE_SRC),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"reference subprocess failed:\n{proc.stderr[-4000:]}")
    return json.loads(proc.stdout.rsplit("@@RESULT@@", 1)[1])
