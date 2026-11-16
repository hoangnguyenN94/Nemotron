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

"""Code-generation rows (Guru's codegen files): a reply is correct when its program passes every unit test.

A row's reference is ``CODE_PREFIX`` + JSON, one of two kinds:

- ``{"kind": "stdio", "inputs": [...], "outputs": [...]}``: the program reads stdin and writes stdout; an output
  matches when its whitespace-separated tokens equal the expected ones (numbers within 1e-6, as most judges allow).
- ``{"kind": "functional", "test": "def check(candidate): ...", "entry_point": "Solution().f"}``: LeetCode style; the
  program defines the solution, ``check(<entry_point>)`` asserts on it.

The program is the reply's last fenced code block. It runs in a fresh Python process per test (stdio) or once
(functional), in an empty temporary directory with a cleared environment, under CPU-time, address-space and file-size
limits and a wall-clock timeout. This is containment for the job's own scratch space, not a security boundary: run it
only inside a disposable training/eval container.

Vendored from the reference implementation (behaviour unchanged).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any

CODE_PREFIX = "code:"
TIMEOUT = 6.0  # seconds per run, LiveCodeBench's per-test limit
MAX_TESTS = 20
MEMORY = 2 << 30  # address space per run
# LeetCode solutions assume these names (the platform's preamble)
PRELUDE = (
    "import sys, math, heapq, bisect, itertools, functools, collections, string, re, random, operator\n"
    "from typing import *\nfrom functools import cache, lru_cache, reduce\n"
    "from collections import Counter, defaultdict, deque, OrderedDict\nfrom heapq import heappush, heappop, heapify\n"
    "from bisect import bisect_left, bisect_right, insort\nfrom itertools import accumulate, combinations, permutations, product\n"
    "from math import inf, gcd, sqrt, ceil, floor, comb, factorial, log2\n"
    "class ListNode:\n    def __init__(self, val=0, next=None):\n        self.val, self.next = val, next\n"
    "class TreeNode:\n    def __init__(self, val=0, left=None, right=None):\n        self.val, self.left, self.right = val, left, right\n"
    # LeetCodeDataset's test helpers (its tests build and compare lists / trees with these)
    "def list_node(values):\n    head = cur = ListNode()\n    for v in values:\n        cur.next = ListNode(v)\n        cur = cur.next\n"
    "    return head.next\n"
    "def is_same_list(a, b):\n    while a and b:\n        if a.val != b.val:\n            return False\n        a, b = a.next, b.next\n"
    "    return a is None and b is None\n"
    "def tree_node(values):\n    if not values or values[0] is None:\n        return None\n    root = TreeNode(values[0])\n"
    "    q, i = deque([root]), 1\n    while q and i < len(values):\n        node = q.popleft()\n"
    "        if i < len(values) and values[i] is not None:\n            node.left = TreeNode(values[i])\n            q.append(node.left)\n"
    "        i += 1\n        if i < len(values) and values[i] is not None:\n            node.right = TreeNode(values[i])\n"
    "            q.append(node.right)\n        i += 1\n    return root\n"
    "def is_same_tree(p, q):\n    if not p and not q:\n        return True\n    if not p or not q or p.val != q.val:\n        return False\n"
    "    return is_same_tree(p.left, q.left) and is_same_tree(p.right, q.right)\n"
    "sys.setrecursionlimit(1 << 20)\n"
)  # fmt: skip
_FENCE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.S | re.I)


def reference_of(ref: str | None) -> dict[str, Any] | None:
    if not ref or not str(ref).startswith(CODE_PREFIX):
        return None
    return json.loads(str(ref)[len(CODE_PREFIX) :])


def extract_code(text: str) -> str | None:
    """The reply's last fenced code block (LiveCodeBench's extraction), or None."""
    blocks = _FENCE.findall(text or "")
    return blocks[-1] if blocks else None


# the limits are set by a launcher in the child, which then execs the program: no preexec_fn, which is unsafe in the
# multithreaded trainer that calls this
_LAUNCH = (
    "import os, resource, sys\n"
    f"resource.setrlimit(resource.RLIMIT_CPU, ({int(TIMEOUT) + 1}, {int(TIMEOUT) + 1}))\n"
    f"resource.setrlimit(resource.RLIMIT_AS, ({MEMORY}, {MEMORY}))\n"
    "resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))\n"
    "os.execv(sys.executable, [sys.executable, '-I', sys.argv[1]])\n"
)


def _run(path: str, cwd: str, stdin: str = "") -> tuple[int, str]:
    env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "HOME": cwd}
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _LAUNCH, path], input=stdin, capture_output=True, text=True,
                           cwd=cwd, env=env, timeout=TIMEOUT * 2, start_new_session=True)  # fmt: skip
        return p.returncode, p.stdout
    except (subprocess.TimeoutExpired, OSError):
        return -1, ""


def _same(out: str, want: str) -> bool:
    a, b = out.split(), want.split()
    if a == b:
        return True
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            if abs(float(x) - float(y)) > 1e-6 * max(1.0, abs(float(y))):
                return False
        except ValueError:
            return False
    return True


def passes(reference: str, text: str) -> bool:
    """Whether the reply's program passes every test of the reference (at most MAX_TESTS of them). Any failure to
    run it counts as not passing, never as an error."""
    try:
        return _passes(reference, text)
    except Exception:  # noqa: BLE001
        return False


def _passes(reference: str, text: str) -> bool:
    ref, code = reference_of(reference), extract_code(text)
    if code is None:
        return False
    with tempfile.TemporaryDirectory(prefix="cx") as d:
        path = os.path.join(d, "main.py")
        if ref["kind"] == "functional":
            with open(path, "w") as f:
                f.write(PRELUDE + "\n" + code + "\n\n" + ref["test"] + f"\n\ncheck({ref['entry_point']})\n")
            return _run(path, d)[0] == 0
        with open(path, "w") as f:
            f.write(code)
        for stdin, want in list(zip(ref["inputs"], ref["outputs"]))[:MAX_TESTS]:
            rc, out = _run(path, d, stdin)
            if rc != 0 or not _same(out, want):
                return False
        return True
