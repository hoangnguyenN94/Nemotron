# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""``data_prep/self_harvest`` import mode vs the reference implementation's row selection on synthetic harvests.

The reference side runs its row loading, OFF length and solve-rate functions and its selection logic (Stage 2:
hard rows below solved_at 0.5 repeated to hard_share 0.3; Stage 1: no repetition) in a subprocess; token counts use
one token per character on both sides.
"""

from __future__ import annotations

import json
import random

import pytest

from nemotron.steps.data_prep.self_harvest import harvest
from tests.steps.rl.nemo_rl.anchored_rlvr.reference import RECIPES, needs_reference, run_reference

pytestmark = needs_reference

REFERENCE_SCRIPT = f"""
import ast, random
from typing import Any
from pathlib import Path
from nemotron.recipes.latent.loop.bench import score
from nemotron.recipes.latent.loop.scoring import ifeval_doc
from nemotron.recipes.latent.stage0_teacher.prompts import split_of
from nemotron.recipes.latent.stage0_teacher.toolcall import TOOLCALL_PREFIX
from nemotron.recipes.latent.stage0_teacher.codeexec import CODE_PREFIX

ns = dict(Any=Any, Path=Path, json=json, score=score, ifeval_doc=ifeval_doc, split_of=split_of,
          TOOLCALL_PREFIX=TOOLCALL_PREFIX, CODE_PREFIX=CODE_PREFIX)
ns["LABEL_SOURCES"] = ("verified", "majority")
def take(path, names):
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), ns)
R = {str(RECIPES)!r}
take(R + "/latent/stage2_train/train.py", ["_read_records"])
take(R + "/latent/loop/data.py", ["load_rows"])
take(R + "/latent_parallel/rl/train.py", ["off_steps", "solve_counts", "off_solve_rates"])

class Enc:
    def __init__(self, n): self.input_ids = list(range(n))
class Tok:
    def __call__(self, text, add_special_tokens=False): return Enc(len(text))

cfg = dict(max_prompt_chars=6000, max_trace_chars=32000, max_response_chars=6000)
on, off, seed = Path(payload["on"]), Path(payload["off"]), payload["seed"]
result = {{}}
for stage in (1, 2):
    rows = [r for r in ns["load_rows"](on, "train", cfg) if r["label"] is not None]
    rows = [r for r in rows if len(r["thinking"]) <= 32000]
    target = ns["off_steps"](off, Tok(), {{r["id"] for r in rows}})
    rows = [dict(r, off_steps=target[r["id"]]) for r in rows if r["id"] in target]
    if stage == 2:  # solved_at 0.5, hard_share 0.3
        og = {{"solved_at": 0.5, "hard_share": 0.3}}
        rates = ns["off_solve_rates"](off, rows)
        rows = [dict(r, off_solved=rates.get(r["id"], 1.0)) for r in rows]
        hard = [r for r in rows if r["off_solved"] < og.get("solved_at", 0.5)]
        if hard and og.get("hard_share"):
            times = round(og["hard_share"] / (1 - og["hard_share"]) * (len(rows) - len(hard)) / len(hard))
            rows += hard * max(0, times - 1)
    random.Random(seed).shuffle(rows)
    result[stage] = [[r["id"], r["off_steps"], r.get("off_solved"), r["thinking"], r["label"]] for r in rows]
"""


def _train_ids(n: int) -> list[str]:
    out, i = [], 0
    while len(out) < n:
        pid = f"mix/{i}"
        if harvest.split_of(pid) == "train":
            out.append(pid)
        elif len(out) % 4 == 0 and harvest.split_of(pid) != "train":
            out.append(pid)  # some val/test ids: must be dropped
        i += 1
    return out


def make_harvests(tmp_path, n: int = 60, seed: int = 0):
    rng = random.Random(seed)
    on_recs, off_recs = [], []
    for k, pid in enumerate(_train_ids(n)):
        gold = str(rng.randint(1, 50)) if k % 3 else "ABCD"[k % 4]
        source = ["verified", "majority", "majority_ref_mismatch", None][k % 7 % 4]
        samples = []
        for j in range(4):
            right = rng.random() < 0.7
            ans = gold if right else "999"
            samples.append(
                {
                    "trace": "think " * rng.randint(1, 40) + ("x" * 33000 if k == 5 and j == 0 else ""),
                    "post": f"So \\boxed{{{ans}}}" if not (k == 7 and j < 3) else "",
                    "finished": not (k % 11 == 0 and j == 1),
                }
            )
        keep = [j for j, s in enumerate(samples) if gold in s["post"]]
        on_recs.append(
            {
                "id": pid,
                "domain": "math/x",
                "reference": None if k % 13 == 0 else gold,
                "messages": [{"role": "user", "content": "Q" * (7000 if k == 9 else 20) + f" #{k}"}],
                "label": {"source": source, "value": gold if source else None, "span": gold, "keep": keep},
                "samples": samples,
            }
        )
        if k % 10 == 4:
            continue  # no OFF record: the row is dropped
        p_off = [1.0, 1.0, 0.95, 0.0, 1.0, 1.0, 1.0, 0.9, 1.0, 1.0][k % 10]
        off_samples = [
            {
                "trace": "",
                "post": f"\\boxed{{{gold if rng.random() < p_off else '7777'}}}" * rng.randint(1, 3),
                "finished": rng.random() < 0.9,
            }
            for _ in range(rng.choice([1, 4, 8]))
        ]
        if k % 17 == 0:
            off_samples = []
        off_recs.append({"id": pid, "domain": "math/x", "messages": [], "samples": off_samples})
    on_path, off_path = tmp_path / "on.jsonl", tmp_path / "off.jsonl"
    on_path.write_text("".join(json.dumps(r) + "\n" for r in on_recs))
    off_path.write_text("".join(json.dumps(r) + "\n" for r in off_recs))
    return on_path, off_path


@pytest.mark.parametrize("seed", [0, 1])
def test_import_rows_match_reference_selection(tmp_path, seed: int) -> None:
    on_path, off_path = make_harvests(tmp_path, seed=seed)
    ref = run_reference(REFERENCE_SCRIPT, {"on": str(on_path), "off": str(off_path), "seed": 0})
    for stage in (1, 2):
        rows, summary = harvest.import_rows(on_path, off_path, len, stage=stage, seed=0)
        ours = [[r["id"], r["L_off"], r["g"], r["thinking"], r["label"]] for r in rows]
        theirs = ref[str(stage)]
        assert [o[0] for o in ours] == [t[0] for t in theirs], f"stage {stage}: row order differs"
        for o, t in zip(ours, theirs):
            assert o[1] == pytest.approx(t[1], abs=1e-9) and o[3] == t[3] and o[4] == t[4]
            if stage == 2:
                assert o[2] == pytest.approx(t[2], abs=1e-12)
        assert summary["rows"] == len(theirs)
    # the fixture must exercise the repetition and the dropped rows
    _, s2 = harvest.import_rows(on_path, off_path, len, stage=2, seed=0)
    assert s2["hard_copies"] > 1 and s2["rows"] > s2["unique_rows"]


def test_write_jsonl_records_are_response_dataset_rows(tmp_path) -> None:
    on_path, off_path = make_harvests(tmp_path)
    rows, _ = harvest.import_rows(on_path, off_path, len, stage=2)
    n = harvest.write_jsonl(rows, tmp_path / "out" / "stage2.jsonl")
    lines = (tmp_path / "out" / "stage2.jsonl").read_text().splitlines()
    assert n == len(lines) == len(rows)
    rec = json.loads(lines[0])
    assert set(rec) == {"chat_json", "messages", "id", "label", "domain", "L_off", "g", "trace"}
    assert rec["chat_json"] == ""  # no tools in the fixture
    assert rec["messages"][0]["role"] == "user"
