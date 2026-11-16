# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Advantage parity: the anchored estimators vs the reference implementation's objectives and trainer (≤ 1e-5).

Synthetic rollout batches cover all-correct, all-wrong and mixed groups, rewards constant within a group, g in
{0, 1} and between, rollouts shorter and longer than L_off, and multi-rank batch statistics. No NeMo-RL needed: the
estimator classes run on a minimal stand-in of NeMo-RL's rollout batch.
"""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import advantage as adv  # noqa: E402
from tests.steps.rl.nemo_rl.anchored_rlvr.reference import (  # noqa: E402
    TRAIN_PY,
    needs_reference,
    reference_function,
    reference_objectives,
)

pytestmark = needs_reference
TOL = 1e-5
G = 8


def synthetic_batch(seed: int, prompts: int = 16, group: int = G) -> dict[str, list]:
    """One step's rollouts, prompt-major: correctness, generated tokens, per-prompt L_off and g."""
    rng = random.Random(seed)
    correct, gen, l_off, g = [], [], [], []
    for p in range(prompts):
        kind = p % 5
        target = rng.choice([40.0, 180.5, 900.25, 2500.0])
        gate = [0.0, 1.0, 0.25, 0.5, rng.random()][p % 5]
        for _ in range(group):
            if kind == 0:
                c = 1.0  # all correct
            elif kind == 1:
                c = 0.0  # all wrong
            else:
                c = float(rng.random() < 0.5)
            correct.append(c)
            # same length across the group for one kind: speed constant within the group
            gen.append(int(target) - 1 if kind == 3 else rng.randint(5, 7000))
            l_off.append(target)
            g.append(gate)
    return {"correct": correct, "gen": gen, "l_off": l_off, "g": g}


def reference_stage2(b: dict[str, list], group: int = G, ranks: int = 1) -> torch.Tensor:
    """The reference implementation's Stage-2 advantages, with the batch statistics summed over ``ranks`` equal
    slices as in a multi-rank run."""
    obj = reference_objectives()
    steps = [1.0 + n for n in b["gen"]]  # latency: tokens
    speed = obj.gate([min(1.0, t / s) for t, s in zip(b["l_off"], steps)], b["correct"])
    weights = {"correct": 1.0, "speed": 1.0, "capped": 0.0, "wrong_long": 0.0}
    n = len(b["correct"])
    per = n // ranks
    parts = []
    totals = [0.0, 0.0, 0.0]
    for r in range(ranks):
        sl = slice(r * per, (r + 1) * per)
        rew = {"correct": b["correct"][sl], "speed": speed[sl]}
        scale = {"speed": b["g"][sl]}
        for i, x in enumerate(obj.gdpo_stats(obj.gdpo_sums(rew, weights, group, scale=scale))):
            totals[i] += x
        parts.append((rew, scale))
    out = [obj.advantages(rew, weights, group, "gdpo", batch_stats=tuple(totals), scale=scale) for rew, scale in parts]
    return torch.cat(out)


def reference_stage1(correct: list[float], group: int = G) -> torch.Tensor:
    obj = reference_objectives()
    rew = {"correct": correct, "speed": [0.0] * len(correct)}
    weights = {"correct": 1.0, "speed": 0.0, "capped": 0.0, "wrong_long": 0.0}
    stats = obj.gdpo_stats(obj.gdpo_sums(rew, weights, group))
    return obj.advantages(rew, weights, group, "gdpo", batch_stats=stats)


@pytest.mark.parametrize("seed", range(6))
def test_stage2_gated_gdpo_matches_reference(seed: int) -> None:
    b = synthetic_batch(seed)
    ours = adv.gated_gdpo_advantages(b["correct"], b["gen"], b["l_off"], b["g"], G)
    ref = reference_stage2(b)
    assert ours.dtype == ref.dtype == torch.float32
    assert torch.allclose(ours, ref, atol=TOL, rtol=0), (ours - ref).abs().max()


@pytest.mark.parametrize("ranks", [2, 4])
def test_stage2_whole_batch_equals_multi_rank_reference(ranks: int) -> None:
    b = synthetic_batch(100 + ranks)
    ours = adv.gated_gdpo_advantages(b["correct"], b["gen"], b["l_off"], b["g"], G)
    assert torch.allclose(ours, reference_stage2(b, ranks=ranks), atol=TOL, rtol=0)


@pytest.mark.parametrize("seed", range(4))
def test_stage1_correctness_gdpo_matches_reference(seed: int) -> None:
    b = synthetic_batch(200 + seed)
    ours = adv.correctness_advantages(b["correct"], G)
    assert torch.allclose(ours, reference_stage1(b["correct"]), atol=TOL, rtol=0)


def test_constant_group_reward_contributes_zero() -> None:
    # every group constant in c and in speed: no signal at all
    correct = [1.0] * G + [0.0] * G
    gen = [100] * (2 * G)
    out = adv.gated_gdpo_advantages(correct, gen, [50.0] * (2 * G), [1.0] * (2 * G), G)
    assert torch.equal(out, torch.zeros(2 * G))
    assert torch.equal(reference_stage2({"correct": correct, "gen": gen, "l_off": [50.0] * 16, "g": [1.0] * 16}), out)


def test_population_std_and_batch_zscore() -> None:
    r = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    a = adv.group_normalized(r, 4)
    pop = r.std(unbiased=False)
    assert torch.allclose(a, (r - r.mean()) / (pop + adv.EPS))
    z = adv.batch_normalized(a)
    assert abs(float(z.mean())) < 1e-6 and abs(float(z.std(unbiased=False)) - 1.0) < 1e-5


def test_g_zero_removes_speed_term() -> None:
    b = synthetic_batch(7, prompts=2)
    b["g"] = [0.0] * len(b["g"])
    with_speed = adv.gated_gdpo_advantages(b["correct"], b["gen"], b["l_off"], b["g"], G)
    only_c = adv.correctness_advantages(b["correct"], G)
    assert torch.allclose(with_speed, only_c, atol=TOL)


def _dense_reference():
    return reference_function(TRAIN_PY, "dense_term", {"torch": torch})


@pytest.mark.parametrize("seed", range(5))
def test_dense_term_matches_reference(seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    diff = torch.randn(257, generator=gen) * 4
    diff[3], diff[10] = float("nan"), float("inf")
    ref = _dense_reference()(diff.clone(), {"teacher_clip": 3.0, "teacher_center": True})
    assert torch.allclose(adv.dense_term(diff.clone(), 3.0, True), ref, atol=TOL)
    ref_nc = _dense_reference()(diff.clone(), {"teacher_clip": 3.0, "teacher_center": False})
    assert torch.allclose(adv.dense_term(diff.clone(), 3.0, False), ref_nc, atol=TOL)


def test_self_distill_token_advantages_match_reference_composition() -> None:
    """``token_adv = adv[sample] + beta * dense`` as composed by the reference implementation, one micro batch."""
    dense_ref = _dense_reference()
    gen = torch.Generator().manual_seed(11)
    correct = [float(x) for x in (torch.rand(2 * G, generator=gen) < 0.5).tolist()]
    seq = adv.correctness_advantages(correct, G)
    lens = [int(x) for x in torch.randint(1, 60, (2 * G,), generator=gen)]
    student = [torch.randn(n, generator=gen) - 2 for n in lens]
    teacher = [torch.randn(n, generator=gen) - 2 if i % 3 else None for i, n in enumerate(lens)]
    ours = adv.self_distill_token_advantages(seq, teacher, student, beta=0.5)
    cfg = {"teacher_clip": 3.0, "teacher_center": True}
    sample = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)])
    dense = torch.cat(
        [dense_ref(t - s, cfg) if t is not None else torch.zeros_like(s) for t, s in zip(teacher, student)]
    )
    ref = seq[sample] + 0.5 * dense
    assert torch.allclose(torch.cat(ours), ref, atol=TOL)


# --- the NeMo-RL estimator classes on a stand-in rollout batch -------------------------------------------------


def _batch(b: dict[str, list], prompt_len: int = 5, prefix: bool = False) -> dict:
    logs, infos = [], []
    n = len(b["correct"])
    for i in range(n):
        p = i // G
        prompt = torch.arange(prompt_len) + 100 * p
        gen_ids = torch.arange(b["gen"][i]) % 50 + 1000
        logs.append(
            [
                {"role": "user", "content": "q", "token_ids": prompt},
                {"role": "assistant", "content": "a", "token_ids": gen_ids},
                {"role": "environment", "content": "", "token_ids": torch.zeros(0, dtype=torch.long)},
            ]
        )
        info = {"id": f"p{p}", "label": "1", "L_off": b["l_off"][i], "g": b["g"][i]}
        if prefix:
            info["teacher_prefix_ids"] = list(range(7 + p))
        infos.append(info)
    width = max(prompt_len + x for x in b["gen"])
    mask = torch.zeros(n, width)
    for i, x in enumerate(b["gen"]):
        mask[i, prompt_len : prompt_len + x] = 1
    prompt_ids = torch.stack([log[0]["token_ids"] for log in logs])
    rb = {"message_log": logs, "extra_env_info": infos}
    return {"batch": rb, "mask": mask, "prompt_ids": prompt_ids, "width": width}


def test_gated_estimator_class_matches_pure_math_and_masks_zero_rows() -> None:
    b = synthetic_batch(3, prompts=4)
    b["gen"] = [min(x, 300) for x in b["gen"]]
    s = _batch(b)
    est = adv.GatedGDPOEstimator(G)
    out = est.compute_advantage(s["prompt_ids"], torch.tensor(b["correct"]), s["mask"], s["batch"])
    pure = adv.gated_gdpo_advantages(b["correct"], b["gen"], b["l_off"], b["g"], G)
    assert out.shape == s["mask"].shape
    assert torch.allclose(out[:, 0], pure)
    assert torch.equal(est.keep, pure != 0)
    td = {"sample_mask": torch.ones(len(b["correct"]))}
    est.apply_sample_mask(td)
    assert torch.equal(td["sample_mask"], (pure != 0).float())


def test_estimator_rejects_non_grouped_layout() -> None:
    b = synthetic_batch(4, prompts=2)
    s = _batch(b)
    swapped = s["prompt_ids"].clone()
    swapped[[0, G]] = swapped[[G, 0]]
    # without row ids the prompt tokens decide
    with pytest.raises(ValueError):
        adv.GatedGDPOEstimator(G).compute_advantage(swapped, torch.tensor(b["correct"]), s["mask"], None)
    # with row ids, a rollout of another prompt inside a group is caught
    infos = [dict(i, id=f"p{k // G}") for k, i in enumerate(s["batch"]["extra_env_info"])]
    infos[0], infos[G] = infos[G], infos[0]
    with pytest.raises(ValueError):
        adv.check_groups(swapped, G, {"extra_env_info": infos})


def test_group_check_uses_row_ids_over_prompt_tokens() -> None:
    """Rollouts of one prompt whose rebuilt prompt tokens differ (prompt truncated at the input cap) still group."""
    b = synthetic_batch(4, prompts=2)
    s = _batch(b)
    ids = s["prompt_ids"].clone()
    ids[1, -1] = ids[1, -1] + 1  # one rollout's rebuilt prompt differs
    infos = [dict(i, id=f"p{k // G}") for k, i in enumerate(s["batch"]["extra_env_info"])]
    adv.check_groups(ids, G, {"extra_env_info": infos})
    with pytest.raises(ValueError):
        adv.check_groups(ids, G, None)


class _FakePolicy:
    """``get_reference_policy_logprobs`` stand-in: a deterministic log-prob per (position, token)."""

    def __init__(self):
        self.calls = []

    def get_reference_policy_logprobs(self, data):
        self.calls.append(data)
        ids = data["input_ids"].float()
        pos = torch.arange(ids.shape[1]).float()
        return {"reference_logprobs": -(torch.sin(ids * 0.37 + pos * 0.11) ** 2) - 0.05}


def test_self_distill_estimator_places_teacher_term_on_generated_tokens(monkeypatch) -> None:
    import sys
    import types

    # BatchedDataDict stand-in so the estimator runs without NeMo-RL
    mod = types.ModuleType("nemo_rl.distributed.batched_data_dict")
    mod.BatchedDataDict = dict
    for name in ("nemo_rl", "nemo_rl.distributed"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "nemo_rl.distributed.batched_data_dict", mod)

    b = synthetic_batch(5, prompts=2)
    b["gen"] = [10 + (i % 7) for i in range(len(b["gen"]))]
    s = _batch(b, prefix=True)
    s["batch"]["extra_env_info"][1].pop("teacher_prefix_ids")  # one rollout without a teacher view
    gen = torch.Generator().manual_seed(0)
    prev = -torch.rand(len(b["gen"]), s["width"], generator=gen)
    est = adv.SelfDistillEstimator(G, beta=0.5, max_seq_len=10_000)
    est.policy = _FakePolicy()
    out = est.compute_advantage(
        s["prompt_ids"], torch.tensor(b["correct"]), s["mask"], s["batch"], logprobs_policy=prev
    )

    seq = adv.correctness_advantages(b["correct"], G)
    ref_lp = est.policy.calls[0]
    teacher_all = _FakePolicy().get_reference_policy_logprobs(ref_lp)["reference_logprobs"]
    for i, n in enumerate(b["gen"]):
        start = 5
        student = prev[i, start : start + n]
        if i == 1:
            expect = torch.full((n,), float(seq[i]))
        else:
            plen = 7 + i // G
            teacher = teacher_all[i, plen : plen + n]
            expect = seq[i] + 0.5 * adv.dense_term(teacher - student)
        assert torch.allclose(out[i, start : start + n], expect, atol=TOL), i
        assert torch.allclose(out[i, :start], torch.full((start,), float(seq[i])))
    assert est.keep is None
    assert 0 < est.last_metrics["anchored/teacher_cover"] < 1
