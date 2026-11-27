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

"""Advantage estimators of the anchored RLVR recipe, as NeMo-RL advantage estimators.

Two stages, one rollout group of G samples per prompt, laid out prompt-major (NeMo-RL's ``repeat_interleave``):

- Stage 2, ``GatedGDPOEstimator`` (thinking ON). Rewards per rollout: correctness ``c`` and
  ``speed = c * min(1, L_off / L)``, ``L = 1 + generated tokens``, ``L_off`` the prompt's own non-thinking length.
  ``A = Â_c + g * Â_speed`` (GDPO: each reward normalised within its group, population std, a reward constant in its
  group contributes 0; ``g`` the prompt's non-thinking solve rate), then a z-score over the whole batch. Rollouts with
  a zero advantage take no part in the update (their ``sample_mask`` is cleared).
- Stage 1, ``SelfDistillEstimator`` (thinking OFF). The sequence advantage is GDPO on ``c`` alone (then the batch
  z-score); every rollout also gets a dense per-token term ``β * centre(clip(log p_T - log p_π, ±3))`` from a
  teacher: the base model (adapter off, NeMo-RL's reference policy) reading the prompt with thinking ON, the prompt's
  own correct trace, the think close, then the student's tokens.

The pure math (``group_normalized`` .. ``dense_term``) needs only torch and matches the reference implementation.
NeMo-RL is imported lazily, so this module imports without it.
"""

from __future__ import annotations

import re

from collections.abc import Sequence
from typing import Any

import torch

EPS = 1e-6

STEP_METRICS: dict[str, float] = {}
"""The current step's ``anchored/*`` metrics, added to the ``train`` line of ``metrics.jsonl`` by the runner."""


# ---------------------------------------------------------------------------
# Pure math (torch only)
# ---------------------------------------------------------------------------


def group_normalized(rewards: Sequence[float] | torch.Tensor, group: int, eps: float = EPS) -> torch.Tensor:
    """(N,) float64: each reward minus its group mean over the group's population std; 0 where the std is ≤ eps.

    A reward constant within its group contributes 0, not 0/eps."""
    g = torch.as_tensor(rewards, dtype=torch.float64).view(-1, group)
    a = g - g.mean(1, keepdim=True)
    std = g.std(1, keepdim=True, unbiased=False)
    return torch.where(std > eps, a / (std + eps), torch.zeros_like(a)).view(-1)


def gdpo_sums(
    rewards: dict[str, Sequence[float]],
    weights: dict[str, float],
    group: int,
    eps: float = EPS,
    scale: dict[str, Sequence[float]] | None = None,
) -> torch.Tensor:
    """(N,) float64: Σ_k w_k * group_normalized(r_k) * scale_k, over the rewards with a non-zero weight.

    ``scale``: per-sample multipliers of a reward's normalised term (constant within a group: a per-prompt weight,
    which a multiplier on the raw reward could not give, as the group normalisation divides it out)."""
    names = [k for k in weights if weights[k]]
    scale = scale or {}
    return sum(
        weights[k]
        * group_normalized(rewards[k], group, eps).view(-1, group)
        * (torch.as_tensor(scale[k], dtype=torch.float64).view(-1, group) if k in scale else 1.0)
        for k in names
    ).view(-1)


def batch_normalized(a: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """(N,) float32: ``a`` z-scored over the whole batch (population std); all 0 when the std is ≤ eps.

    The batch statistics are computed from (count, sum, sum of squares)."""
    n, s, sq = float(a.numel()), float(a.sum()), float((a * a).sum())
    mean = s / max(n, 1)
    std = max(sq / max(n, 1) - mean**2, 0.0) ** 0.5
    return ((a - mean) / (std + eps)).float() if std > eps else torch.zeros_like(a, dtype=torch.float)


def gate(reward: Sequence[float], on: Sequence[float], threshold: float = 1.0) -> list[float]:
    """``reward`` where ``on`` reaches ``threshold``, else 0 (an easy reward paid only once the hard one is met)."""
    return [r if o >= threshold else 0.0 for r, o in zip(reward, on)]


def msg_gate_floor(g: Sequence[float], is_msg: Sequence[bool], floor: float | None) -> list[float]:
    """``agent_signals.msg_gate_floor``: raise the gate of message steps (the agent speaking) to at least ``floor``, so
    every speaking step carries the length reward; other rows and an unset floor leave ``g`` unchanged."""
    if floor is None:
        return list(g)
    return [max(x, float(floor)) if m else x for x, m in zip(g, is_msg)]


def speed_rewards(correct: Sequence[float], gen_tokens: Sequence[int], l_off: Sequence[float]) -> list[float]:
    """``c * min(1, L_off / L)`` per rollout, ``L = 1 + generated tokens`` (end of turn included when generated)."""
    steps = [1.0 + n for n in gen_tokens]
    return gate([min(1.0, t / s) for t, s in zip(l_off, steps)], correct)


AGENT_SIGNAL_KEYS = frozenset(
    {"think_only", "partial", "msg_cover", "write_speed", "reply_speed", "msg_speed", "tool_speed", "msg_gate_floor",
     "capped_msg_nonneg", "nonmsg_tool_speed"}
)


def capped_msg_rollouts(
    is_msg: Sequence[bool], forced: Sequence[bool], think: Sequence[int], cap: int | None
) -> list[bool]:
    """``agent_signals.capped_msg_nonneg`` (v8.1, the think cap of ``anchored.think_cap_msg``): message rollouts whose
    thinking was cut by that short cap (close forced, at most ``cap`` thinking tokens); none when unset."""
    if not cap:
        return [False] * len(is_msg)
    return [bool(m and f and t <= int(cap)) for m, f, t in zip(is_msg, forced, think)]


def clamp_nonneg(adv: torch.Tensor, rows: Sequence[bool]) -> torch.Tensor:
    """``adv`` with negative values set to 0 on ``rows``: a capped (exploration) rollout can be rewarded when short
    and correct, but a short and wrong one does not teach the policy to think longer (0 also leaves the update)."""
    if not any(rows):
        return adv
    mask = torch.as_tensor(list(rows), dtype=torch.bool, device=adv.device)
    return torch.where(mask & (adv < 0), torch.zeros_like(adv), adv)


def agent_signal_rewards(
    labels: Sequence[str | None],
    replies: Sequence[str],
    think: Sequence[int],
    correct: Sequence[float],
    steps: Sequence[float],
    sig: dict[str, Any],
) -> tuple[list[float], list[float], list[float], list[float]]:
    """(correct, speed_ok, speed_w, steps) after the ``agent_signals`` adjustments, on next-action (``toolcall:``)
    rows only; other rows pass through unchanged.

    - ``think_only``: the length is the thinking alone, ``1 + think`` (a voice agent's reply streams to speech);
    - a message step with checkable facts: ``correct`` becomes the share of the expert message's facts stated (0 when
      the action is wrong); the length reward needs a full match and coverage >= ``msg_cover`` (``reply_speed``: any
      correct reply, scaled by its coverage);
    - a message step with nothing checkable: no length reward (``reply_speed``: the full one);
    - other steps with ``partial``: ``correct`` = per-argument ``partial_credit``, length reward only on a full match;
    - ``write_speed`` / ``msg_speed`` scale the length reward on state-changing / message steps (0 keeps their thinking);
    - ``tool_speed`` scales it on every next-action step (``nonmsg_tool_speed``, v8.2: only the non-message ones) (0: no
      length reward on agent turns, so a model whose training
      actions score the same without thinking is not pushed to drop the planning that multi-turn tasks need).

    ``grounded`` (needs the conversation) is not ported."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.scoring import TOOLCALL_PREFIX
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import (
        expected_of,
        is_write,
        message_coverage,
        partial_credit,
    )

    unknown = set(sig) - AGENT_SIGNAL_KEYS
    if unknown:
        raise ValueError(f"agent_signals: unsupported keys {sorted(unknown)} (ported: {sorted(AGENT_SIGNAL_KEYS)})")
    correct, steps = [float(c) for c in correct], [float(x) for x in steps]
    speed_ok, speed_w = list(correct), [1.0] * len(correct)
    for i, (label, t) in enumerate(zip(labels, replies)):
        if not str(label or "").startswith(TOOLCALL_PREFIX):
            continue
        if sig.get("think_only"):
            steps[i] = 1.0 + think[i]
        cov = message_coverage(label, t)
        is_msg = expected_of(label)[0].get("type") == "message"
        if cov is not None:
            if sig.get("reply_speed"):
                speed_ok[i], speed_w[i] = float(correct[i] >= 1.0), cov
            else:
                speed_ok[i] = float(correct[i] >= 1.0 and cov >= sig.get("msg_cover", 1.0))
            correct[i] = cov if correct[i] >= 1.0 else 0.0
        elif is_msg:
            speed_w[i] = 1.0 if sig.get("reply_speed") else 0.0
        elif sig.get("partial"):
            speed_ok[i], correct[i] = correct[i], partial_credit(label, t)
        if is_write(label):
            speed_w[i] *= sig.get("write_speed", 1.0)
        if is_msg:
            speed_w[i] *= sig.get("msg_speed", 1.0)
        speed_w[i] *= sig.get("tool_speed", 1.0)
        if not is_msg:  # v8.2: length reward on tool-call (non-message) steps only; message steps keep tool_speed
            speed_w[i] *= sig.get("nonmsg_tool_speed", 1.0)
    return correct, speed_ok, speed_w, steps


V11_KEYS = frozenset({"nothink", "reply_len", "pre_tool", "budget", "dup_call", "empty_penalty"})


def think_budget(g: float, lo: float, hi: float, alpha: float = 1.0) -> float:
    """v13: the thinking budget of a step from its no-think solve rate g: ``lo`` when the step is solved without
    thinking (g = 1), rising to ``hi`` (the Stage 2 level) when it is not (g = 0)."""
    g = min(1.0, max(0.0, float(g)))
    return float(lo) + (float(hi) - float(lo)) * (1.0 - g) ** float(alpha)


def budget_scores(
    think: Sequence[int], is_agent: Sequence[bool], is_msg: Sequence[bool], g: Sequence[float],
    speed: Sequence[float], speed_ok: Sequence[float], cfg: dict[str, Any],
    trace: Sequence[float | None] | None = None, voice_first: Sequence[bool] | None = None,
    voice_first_msg: Sequence[bool] | None = None,
) -> tuple[list[float], list[float]]:
    """v13 length score s per rollout (and the budget used; 0 for reasoning rows).

    Agent rows keep thinking ON: a reply with fewer than ``min_think`` thinking tokens (the thinking skipped) scores 0,
    otherwise ``speed_ok * min(1, budget / think)`` with the budget from ``think_budget`` (``msg`` or ``tool`` range).
    Reasoning rows keep the Stage 2 term ``g * min(1, L_off / L)`` (already in ``speed``), scaled by ``reason_speed``
    (v14: 0 = correctness only, so reasoning answers are never pushed shorter).

    v16: ``reason_exempt_trace`` (tokens): a reasoning row whose own shortest correct thinking is at least this long is
    scored on correctness only (s = 0), so problems that need long thinking are never pushed shorter.

    v17.2: ``voice_first_msg`` (cfg [lo, hi]): a reply (no tool call expected) on the first step of a caller turn in voice
    mode gets its own budget, so the first spoken words of a turn come fast whether the turn starts with a call or a
    reply (``voice_first`` covers only calls)."""
    s, used = [], []
    min_think = int(cfg.get("min_think", 4))
    exempt = cfg.get("reason_exempt_trace")
    for i in range(len(think)):
        if not is_agent[i]:
            tr = trace[i] if trace is not None else None
            if exempt and tr and float(tr) >= float(exempt):
                s.append(0.0); used.append(0.0)
                continue
            s.append(float(cfg.get("reason_speed", 1.0)) * float(g[i]) * float(speed[i])); used.append(0.0)
            continue
        lo, hi = cfg["msg"] if is_msg[i] else cfg["tool"]
        if voice_first is not None and voice_first[i] and cfg.get("voice_first"):
            lo, hi = cfg["voice_first"]  # v16 RL: the first step of a caller turn in voice mode thinks briefly
        if voice_first_msg is not None and voice_first_msg[i] and cfg.get("voice_first_msg"):
            lo, hi = cfg["voice_first_msg"]  # v17.2: first-step replies in voice mode think briefly too
        tr = trace[i] if trace is not None else None
        if tr:  # v13 revised: the step's own shortest correct thinking, tightened where it is solved without thinking
            b = min(float(hi), max(float(lo), float(tr) * (1.0 - float(cfg.get("g_tighten", 0.5)) * float(g[i]))))
        else:
            b = think_budget(g[i], lo, hi, float(cfg.get("alpha", 1.0)))
        used.append(b)
        s.append(0.0 if think[i] < min_think else float(speed_ok[i]) * min(1.0, b / max(1.0, float(think[i]))))
    return s, used


def nothink_flags(message_logs: Sequence[list[dict[str, Any]]], close_id: int) -> tuple[list[bool], list[bool]]:
    """(forced, free) no-think per rollout (v11): the first generated token is the think close, with behaviour
    log-prob exactly 0 (appended by the vLLM worker) or sampled by the policy itself."""
    forced, free = [], []
    for m in message_logs:
        first = m[assistant_index(m)]
        ids = _ids(first)
        lp = first.get("generation_logprobs")
        at0 = bool(ids) and ids[0] == close_id
        zero = at0 and lp is not None and len(lp) > 0 and float(lp[0]) == 0.0
        forced.append(bool(zero))
        free.append(bool(at0 and not zero))
    return forced, free


def words(text: str) -> int:
    return len(str(text or "").split())


def preamble(reply: str) -> str | None:
    """Text before the first tool call of a reply ("" when the call comes first), or None when there is no call."""
    i = str(reply or "").find("<tool_call>")
    if i < 0:
        i = str(reply or "").find("<|tool_call>")
    return None if i < 0 else reply[:i].strip()


def nothink_speed_constraint(
    speed: Sequence[float], correct: Sequence[float], nothink: Sequence[bool], group: int, margin: float | None
) -> list[float]:
    """v11 (AdaptThink-style constraint, ``nothink.margin``): in each group, no-think rollouts keep their length reward
    only when their mean correctness is within ``margin`` of the group's thinking rollouts; otherwise it is 0, so
    skipping the thinking is never paid for where it costs accuracy. Groups without both kinds are left alone."""
    if margin is None:
        return list(speed)
    out = list(speed)
    for g0 in range(0, len(out), group):
        idx = range(g0, min(g0 + group, len(out)))
        nt = [i for i in idx if nothink[i]]
        th = [i for i in idx if not nothink[i]]
        if not nt or not th:
            continue
        acc_nt = sum(correct[i] for i in nt) / len(nt)
        acc_th = sum(correct[i] for i in th) / len(th)
        if acc_nt < acc_th - float(margin):
            for i in nt:
                out[i] = 0.0
    return out


def nothink_safe_groups(
    correct: Sequence[float], nothink: Sequence[bool], g: Sequence[float], group: int, margin: float,
    g_safe: float = 0.75, min_each: int = 2,
) -> list[bool]:
    """v11d: per rollout, whether skipping the thinking is safe for its prompt. Measured live in the group (no-think
    accuracy >= thinking accuracy - ``margin``) when it holds at least ``min_each`` of each kind, else the harvest's
    no-think solve rate ``g >= g_safe``."""
    out = []
    for g0 in range(0, len(correct), group):
        idx = list(range(g0, min(g0 + group, len(correct))))
        nt = [i for i in idx if nothink[i]]
        th = [i for i in idx if not nothink[i]]
        if len(nt) >= min_each and len(th) >= min_each:
            safe = sum(correct[i] for i in nt) / len(nt) >= sum(correct[i] for i in th) / len(th) - margin
        else:
            safe = float(g[g0]) >= g_safe
        out += [safe] * len(idx)
    return out


def correctness_first_rewards(
    correct: Sequence[float], nothink: Sequence[bool], safe: Sequence[bool], speed: Sequence[float],
    g: Sequence[float], lam: float, extras: Sequence[Sequence[float]] = (), extra_w: Sequence[float] = (),
    wrong_skip: float = 0.0,
) -> list[float]:
    """v11d: ``r = c * (1 + lam * s) + sum_k w_k * e_k`` with every extra term already 0 for a wrong answer, so a wrong
    answer always scores 0 and only correct answers are ranked by the bonuses. ``s`` = 1 for a no-think answer where
    skipping is safe, 0 where it is not, ``g * speed`` (the Stage 2 length term toward L_off) for a thinking answer."""
    out = []
    for i, c in enumerate(correct):
        s = (1.0 if safe[i] else 0.0) if nothink[i] else float(g[i]) * float(speed[i])
        r = float(c) * (1.0 + lam * s)
        if nothink[i] and float(c) <= 0.0:  # v11g: a wrong skip scores below a wrong thinking answer
            r -= float(wrong_skip)
        for e, w in zip(extras, extra_w):
            r += float(w) * float(e[i])
        out.append(r)
    return out


def reply_len_rewards(replies: Sequence[str], is_msg: Sequence[bool], ok: Sequence[float],
                      target: int | Sequence[int]) -> list[float]:
    """v11 reply-length reward on message steps (the agent speaking): ``ok * min(1, target / words)``, 0 elsewhere
    (constant within a non-message group, so it adds nothing there). v15: ``target`` may be per rollout (voice-mode
    rows a tighter spoken budget than plain text rows)."""
    ts = [int(target)] * len(replies) if isinstance(target, (int, float)) else [int(x) for x in target]
    return [float(o) * min(1.0, t_ / max(1, words(r))) if m else 0.0 for r, m, o, t_ in zip(replies, is_msg, ok, ts)]


def _content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(s or "").lower()) if len(w) >= 4}


def echoes(line: str, earlier: Sequence[str] | None, overlap: float = 0.6) -> bool:
    """v15: whether a spoken line closely repeats one of the agent's earlier lines (share of its content words)."""
    cw = _content_words(line)
    return bool(cw) and any(len(cw & _content_words(e)) / len(cw) > overlap for e in earlier or [])


DONE_CLAIM = re.compile(
    r"\b(i've|i have|has been|have been|is now|are now|successfully|all set|is done|is complete|completed|updated|"
    r"cancell?ed|booked|processed|issued|refunded|scheduled)\b", re.I)


def pre_tool_rewards(
    replies: Sequence[str], is_call: Sequence[bool], want: Sequence[bool | None], ok: Sequence[float], max_words: int,
    first: Sequence[bool | None] | None = None, earlier: Sequence[Sequence[str] | None] | None = None,
    neutral: bool = False, no_claims: bool = False,
) -> list[float]:
    """v11 speak-before-tools reward on function-call steps whose row carries the flag: with the instruction, one short
    lead-in (1..max_words words) before the call; without it, no text before the call (APIs such as τ²'s reject a
    message with both). Paid only when the action is right (``ok``); 0 on other rows.

    v15 (natural lead-ins, when ``first`` is given): with the instruction, the lead-in belongs only before the FIRST
    call of a turn (the step right after the caller spoke) and must not echo an earlier line of the agent (``earlier``);
    a chained call (after a tool result) is rewarded for staying silent.

    v16 ``neutral``: silence where no lead-in belongs (chained voice calls, plain calls) scores 0 and talking there -1,
    so the only positive term is the lead-in on a first call (v15.1 paid silence on the many chained / plain calls and
    the shared policy learned to stay silent everywhere: first-call lead-ins fell 42% -> 22.5%).
    v16 ``no_claims``: a lead-in that claims an action is already done ("I've updated…") earns nothing."""
    out = []
    for i, (r, c, w, o) in enumerate(zip(replies, is_call, want, ok)):
        if not c or w is None:
            out.append(0.0)
            continue
        pre = preamble(r)
        lead = bool(w) and (first is None or first[i] is not False)
        if lead:
            good = pre is not None and 1 <= words(pre) <= max_words and not echoes(pre, (earlier or [None] * len(replies))[i])
            if good and no_claims and DONE_CLAIM.search(pre):
                good = False
            out.append(float(o) * float(good))
        elif neutral:
            out.append(-float(o) if (pre is not None and pre != "") else 0.0)
        else:
            out.append(float(o) * float(pre is not None and pre == ""))
    return out


def signal_speed_rewards(
    steps: Sequence[float], l_off: Sequence[float], speed_ok: Sequence[float], speed_w: Sequence[float]
) -> list[float]:
    """``gate(min(1, L_off / L), speed_ok) * speed_w``: the length reward with ``agent_signals``."""
    return [x * w for x, w in zip(gate([min(1.0, t / s) for t, s in zip(l_off, steps)], speed_ok), speed_w)]


def gated_gdpo_advantages(
    correct: Sequence[float],
    gen_tokens: Sequence[int],
    l_off: Sequence[float],
    g: Sequence[float],
    group: int,
    w_correct: float = 1.0,
    w_speed: float = 1.0,
    eps: float = EPS,
) -> torch.Tensor:
    """(N,) float32 Stage-2 sequence advantages: ``z_batch(w_c Â_c + w_s g Â_speed)``."""
    rewards = {"correct": list(correct), "speed": speed_rewards(correct, gen_tokens, l_off)}
    weights = {"correct": w_correct, "speed": w_speed}
    return batch_normalized(gdpo_sums(rewards, weights, group, eps, {"speed": list(g)}), eps)


def signal_gdpo_advantages(
    correct: Sequence[float],
    speed: Sequence[float],
    g: Sequence[float],
    group: int,
    w_correct: float = 1.0,
    w_speed: float = 1.0,
    eps: float = EPS,
) -> torch.Tensor:
    """``gated_gdpo_advantages`` with precomputed rewards (the agent-signal path)."""
    rewards = {"correct": list(correct), "speed": list(speed)}
    weights = {"correct": w_correct, "speed": w_speed}
    return batch_normalized(gdpo_sums(rewards, weights, group, eps, {"speed": list(g)}), eps)


def correctness_advantages(correct: Sequence[float], group: int, eps: float = EPS) -> torch.Tensor:
    """(N,) float32 Stage-1 sequence advantages: GDPO on correctness alone, then the batch z-score."""
    return batch_normalized(gdpo_sums({"correct": list(correct)}, {"correct": 1.0}, group, eps), eps)


def dense_term(diff: torch.Tensor, clip: float = 3.0, center: bool = True) -> torch.Tensor:
    """Per-token teacher term ``log p_teacher - log p_student`` of one sequence, clipped to ±``clip`` and centred.

    A non-finite token contributes 0. The sequence's overall standing is the outcome reward's job, and a uniform
    style gap (ON summaries vs OFF working) must not swamp it."""
    diff = torch.where(torch.isfinite(diff), diff, torch.zeros_like(diff))
    d = diff.clamp(-clip, clip) if clip else diff
    return d - d.mean() if center and d.numel() else d


def self_distill_token_advantages(
    seq_adv: torch.Tensor,
    teacher_lp: Sequence[torch.Tensor | None],
    student_lp: Sequence[torch.Tensor],
    beta: float = 0.5,
    clip: float = 3.0,
    center: bool = True,
) -> list[torch.Tensor]:
    """Per rollout, (n_tokens,) advantages: the sequence advantage plus ``beta * dense_term`` where a teacher view
    exists (the sequence advantage alone where it does not)."""
    out = []
    for a, t, s in zip(seq_adv, teacher_lp, student_lp):
        base = torch.full_like(s, float(a))
        out.append(base + beta * dense_term(t - s.detach(), clip, center) if t is not None else base)
    return out


# ---------------------------------------------------------------------------
# Rollout batch helpers (NeMo-RL message logs; no NeMo-RL import needed)
# ---------------------------------------------------------------------------


def assistant_index(message_log: list[dict[str, Any]]) -> int:
    """Index of the first assistant message: everything before it is the prompt."""
    for i, m in enumerate(message_log):
        if m["role"] == "assistant":
            return i
    raise ValueError("rollout has no assistant message")


def _ids(m: dict[str, Any]) -> list[int]:
    ids = m["token_ids"]
    return ids.tolist() if hasattr(ids, "tolist") else list(ids)


def generated_ids(message_log: list[dict[str, Any]]) -> list[int]:
    """The rollout's tokens after the prompt: every turn, with a forced close (the Stage-2 observation) in place,
    as in the reference implementation."""
    return [t for m in message_log[assistant_index(message_log) :] for t in _ids(m)]


def think_tokens(message_log: list[dict[str, Any]], close_id: int) -> int:
    """Thinking tokens of a Stage-2 rollout: the first turn's tokens before its own close, or all of them when the
    close was forced at the cap."""
    first = _ids(message_log[assistant_index(message_log)])
    return first.index(close_id) if close_id in first else len(first)


def reply_text(message_log: list[dict[str, Any]], close_text: str, eot_text: str) -> str:
    """The scored reply text (what the environment scored; "" for no reply), from the turns' decoded contents."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.env import reply_of

    text = "".join(str(m["content"]) for m in message_log if m["role"] in ("assistant", "environment"))
    return reply_of(text, thinking=True, close_text=close_text, eot_text=eot_text) or ""


def prompt_length(message_log: list[dict[str, Any]]) -> int:
    """Tokens before the generated ones in the flattened training sequence."""
    return sum(len(m["token_ids"]) for m in message_log[: assistant_index(message_log)])


def close_counts(message_log: list[dict[str, Any]], close_id: int) -> tuple[bool, bool]:
    """(closed on its own, close forced) of a Stage-2 rollout: the close sampled in the first turn, or appended by
    the environment at the thinking cap."""
    turns = message_log[assistant_index(message_log) :]
    return close_id in _ids(turns[0]), any(m["role"] == "environment" and _ids(m) for m in turns)


def check_groups(prompt_ids: torch.Tensor | None, group: int, repeated_batch: Any = None) -> None:
    """Fail loudly unless rows come in contiguous blocks of ``group`` rollouts of the same prompt.

    Rows are matched by their dataset id (``extra_env_info[i]["id"]``) when the batch carries it: the prompt tokens
    NeMo-RL hands the estimator are rebuilt from each rollout's message log by token length, which can differ between
    rollouts of one prompt (e.g. a prompt truncated at ``data.max_input_seq_length``). Otherwise the prompt tokens."""
    infos = (repeated_batch or {}).get("extra_env_info") if hasattr(repeated_batch, "get") else None
    ids = [(i or {}).get("id") for i in infos] if infos else None
    if ids and all(x is not None for x in ids):
        if len(ids) % group:
            raise ValueError(f"{len(ids)} rollouts are not a multiple of the group size {group}")
        if any(len(set(ids[k : k + group])) != 1 for k in range(0, len(ids), group)):
            raise ValueError("rollouts are not laid out prompt-major in groups of num_generations_per_prompt")
        return
    if prompt_ids is None:
        return
    if prompt_ids.shape[0] % group:
        raise ValueError(f"{prompt_ids.shape[0]} rollouts are not a multiple of the group size {group}")
    blocks = prompt_ids.view(-1, group, *prompt_ids.shape[1:])
    if not bool((blocks == blocks[:, :1]).all()):
        raise ValueError("rollouts are not laid out prompt-major in groups of num_generations_per_prompt")


# ---------------------------------------------------------------------------
# NeMo-RL estimators
# ---------------------------------------------------------------------------


class _AnchoredEstimator:
    """Common state: the group size and the rollouts kept in the update (``keep``; None: all)."""

    def __init__(self, group: int, eps: float = EPS):
        self.group = group
        self.eps = eps
        self.keep: torch.Tensor | None = None
        self.last_metrics: dict[str, float] = {}

    def _metrics(self, metrics: dict[str, float]) -> None:
        """Keep the step's ``anchored/*`` metrics (NeMo-RL's synchronous loop does not log ``last_metrics``)."""
        self.last_metrics = metrics
        STEP_METRICS.update(metrics)

    def apply_sample_mask(self, train_data: Any) -> None:
        """Clear ``sample_mask`` for rollouts outside the update (the reference trainer left them out entirely: no
        policy-gradient, no KL, no share of the token count)."""
        kl_scale = getattr(self, "kl_scale", None)
        if kl_scale is not None:  # split KL: per-rollout factor on the KL term (plugin/kl_split.SplitKLLossFn)
            train_data["kl_scale"] = kl_scale.to(device=train_data["sample_mask"].device)
        nt_forced = getattr(self, "nt_forced", None)
        if nt_forced is not None:  # v11: forced no-think rollouts (kl_split.nothink_is_fix reweights their close)
            train_data["nt_forced"] = nt_forced.to(device=train_data["sample_mask"].device)
        if self.keep is None:
            return
        mask = train_data["sample_mask"]
        train_data["sample_mask"] = mask * self.keep.to(device=mask.device, dtype=mask.dtype)

    @staticmethod
    def _expand(adv: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return adv.to(mask.device).unsqueeze(-1).expand(mask.shape).clone()


class GatedGDPOEstimator(_AnchoredEstimator):
    """Stage 2: ``z_batch(Â_c + g Â_speed)``; rollouts whose advantage is exactly 0 leave the update."""

    def __init__(self, group: int, w_correct: float = 1.0, w_speed: float = 1.0, eps: float = EPS,
                 close_id: int | None = None, agent_signals: dict[str, Any] | None = None,
                 close_text: str | None = None, eot_text: str | None = None,
                 kl_split: dict[str, Any] | None = None, v11: dict[str, Any] | None = None):  # fmt: skip
        super().__init__(group, eps)
        self.v11 = dict(v11 or {})
        if set(self.v11) - V11_KEYS:
            raise ValueError(f"anchored.v11: unsupported keys {sorted(set(self.v11) - V11_KEYS)}")
        self.w_correct, self.w_speed, self.close_id = w_correct, w_speed, close_id
        self.kl_split = dict(kl_split or {})
        self.kl_scale: torch.Tensor | None = None
        self.agent_signals = dict(agent_signals or {})
        if self.agent_signals:
            unknown = set(self.agent_signals) - AGENT_SIGNAL_KEYS
            if unknown:
                raise ValueError(f"agent_signals: unsupported keys {sorted(unknown)}")
            if close_id is None or close_text is None or eot_text is None:
                raise ValueError("agent_signals needs close_id, close_text and eot_text")
        self.close_text, self.eot_text = close_text, eot_text

    def compute_advantage(self, prompt_ids, rewards, mask, repeated_batch=None, **kwargs):
        check_groups(prompt_ids, self.group, repeated_batch)
        correct = [float(x) for x in rewards.tolist()]
        logs = repeated_batch["message_log"]
        info = repeated_batch["extra_env_info"]
        gen_tokens = [len(generated_ids(m)) for m in logs]
        l_off = [float(i["L_off"]) for i in info]
        g = [float(i["g"]) for i in info]
        n = max(1, len(correct))
        if self.agent_signals:
            replies = [reply_text(m, self.close_text, self.eot_text) for m in logs]
            think = [think_tokens(m, self.close_id) for m in logs]
            steps = [1.0 + x for x in gen_tokens]
            correct, speed_ok, speed_w, steps = agent_signal_rewards(
                [i.get("label") for i in info], replies, think, correct, steps, self.agent_signals
            )
            speed = signal_speed_rewards(steps, l_off, speed_ok, speed_w)
            from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.kl_split import is_message_label

            msg = [is_message_label(i.get("label")) for i in info]
            g = msg_gate_floor(g, msg, self.agent_signals.get("msg_gate_floor"))
            if self.v11:
                adv, v11_metrics = self._v11_advantages(logs, info, replies, correct, speed, speed_ok, g, msg)
            else:
                adv = signal_gdpo_advantages(correct, speed, g, self.group, self.w_correct, self.w_speed, self.eps)
                v11_metrics = {}
            forced = [close_counts(m, self.close_id)[1] for m in logs]
            capped = capped_msg_rollouts(msg, forced, think, self.agent_signals.get("capped_msg_nonneg"))
            adv = clamp_nonneg(adv, capped)
            tool = [str(i.get("label") or "").startswith("toolcall:") for i in info]
            k = max(1, sum(tool))
            extra = {
                "anchored/tool_share": sum(tool) / n,
                "anchored/tool_acc": sum(c for c, t in zip(correct, tool) if t) / k,
                "anchored/tool_think_tokens": sum(x for x, t in zip(think, tool) if t) / k,
                "anchored/msg_think_tokens": sum(x for x, t in zip(think, msg) if t) / max(1, sum(msg)),
                "anchored/msg_share": sum(msg) / n,
                "anchored/msg_acc": sum(c for c, t in zip(correct, msg) if t) / max(1, sum(msg)),
            }
            # v8.1: share of message rollouts whose thinking hit a cap, and their accuracy vs the uncapped ones
            extra["anchored/msg_forced"] = sum(f for f, t in zip(forced, msg) if t) / max(1, sum(msg))
            short = [m and f for m, f in zip(msg, forced)]
            full = [m and not f for m, f in zip(msg, forced)]
            extra["anchored/msg_acc_capped"] = sum(c for c, t in zip(correct, short) if t) / max(1, sum(short))
            extra["anchored/msg_acc_uncapped"] = sum(c for c, t in zip(correct, full) if t) / max(1, sum(full))
            extra["anchored/msg_clamped"] = sum(capped) / n
            extra.update(v11_metrics)
        else:
            speed = speed_rewards(correct, gen_tokens, l_off)
            adv = gated_gdpo_advantages(correct, gen_tokens, l_off, g, self.group, self.w_correct, self.w_speed, self.eps)
            extra = {}
        self.keep = adv != 0
        if self.kl_split:
            from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.kl_split import kl_scales

            self.kl_scale = torch.tensor(kl_scales(self.kl_split, info), dtype=torch.float32)
            extra["anchored/kl_coef_mean"] = float(self.kl_scale.mean()) * float(self.kl_split["default"])
        metrics = {
            "anchored/acc": sum(correct) / n,
            "anchored/live_share": float(self.keep.float().mean()),
            "anchored/speed": sum(speed) / n,
            "anchored/gen_tokens": sum(gen_tokens) / n,
            **extra,
        }
        if self.close_id is not None:
            counts = [close_counts(m, self.close_id) for m in logs]
            metrics["anchored/closed"] = sum(own for own, _ in counts) / n
            metrics["anchored/forced"] = sum(forced for _, forced in counts) / n
        self._metrics(metrics)
        return self._expand(adv, mask)


def _v11_advantages_impl(self, logs, info, replies, correct, speed, speed_ok, g, msg):
    """v11: GDPO over correctness, the g-gated length reward, the reply-length reward (message steps) and the
    speak-before-tools reward (function-call steps); forced no-think rollouts optionally take no negative advantage."""
    v = self.v11
    n = max(1, len(correct))
    call = [str(i.get("label") or "").startswith("toolcall:") and not m for i, m in zip(info, msg)]
    if v.get("budget"):
        return _v13_advantages(self, logs, info, replies, correct, speed, speed_ok, g, msg)
    forced, free = nothink_flags(logs, self.close_id)
    nt_all = [f or e for f, e in zip(forced, free)]
    ntc = v.get("nothink") or {}
    if ntc.get("reward") == "lexi":
        return _v11d_advantages(self, logs, info, replies, correct, speed, speed_ok, g, msg, forced, free, nt_all)
    speed0 = list(speed)
    speed = nothink_speed_constraint(speed, correct, nt_all, self.group, (v.get("nothink") or {}).get("margin"))
    blocked = sum(1 for a, b, x in zip(speed0, speed, nt_all) if x and a > 0 and b == 0)
    rewards = {"correct": list(correct), "speed": list(speed)}
    weights = {"correct": self.w_correct, "speed": self.w_speed}
    if v.get("reply_len"):
        rewards["reply"] = reply_len_rewards(replies, msg, speed_ok, int(v["reply_len"].get("words", 40)))
        weights["reply"] = float(v["reply_len"].get("w", 0.5))
    if v.get("pre_tool"):
        want = [i.get("pre_tool") for i in info]
        rewards["pre"] = pre_tool_rewards(replies, call, want, speed_ok, int(v["pre_tool"].get("max_words", 30)))
        weights["pre"] = float(v["pre_tool"].get("w", 0.5))
    adv = batch_normalized(gdpo_sums(rewards, weights, self.group, self.eps, {"speed": list(g)}), self.eps)
    self.nt_forced = torch.tensor([float(f) for f in forced], dtype=torch.float32)
    neg_forced = sum(f and a < 0 for f, a in zip(forced, adv.tolist()))
    if (v.get("nothink") or {}).get("nonneg", True):
        adv = clamp_nonneg(adv, forced)
    agent = [str(i.get("label") or "").startswith("toolcall:") for i in info]

    def rate(xs, sel):
        k = sum(sel)
        return sum(x for x, s in zip(xs, sel) if s) / k if k else 0.0

    unforced = [not f for f in forced]
    m = {
        "anchored/nt_forced_share": sum(forced) / n,
        "anchored/nt_speed_blocked": blocked / max(1, sum(nt_all)),
        "anchored/nt_free_agent": rate(free, [a and u for a, u in zip(agent, unforced)]),
        "anchored/nt_free_reason": rate(free, [not a and u for a, u in zip(agent, unforced)]),
        "anchored/nt_acc_forced": rate(correct, forced),
        "anchored/nt_acc_free": rate(correct, free),
        "anchored/nt_acc_think": rate(correct, [not f and not e for f, e in zip(forced, free)]),
        "anchored/nt_forced_negative": neg_forced / n,
        "anchored/msg_reply_words": rate([words(r) for r in replies], msg),
    }
    if "pre" in rewards:
        want = [i.get("pre_tool") for i in info]
        m["anchored/pre_ok_instr"] = rate([r > 0 for r in rewards["pre"]], [c and w is True and o >= 1 for c, w, o in zip(call, want, speed_ok)])
        m["anchored/pre_ok_plain"] = rate([r > 0 for r in rewards["pre"]], [c and w is False and o >= 1 for c, w, o in zip(call, want, speed_ok)])
        m["anchored/pre_any_text_plain"] = rate([bool(preamble(r)) for r in replies], [c and w is False for c, w in zip(call, want)])
    return adv, m


def _v13_advantages(self, logs, info, replies, correct, speed, speed_ok, g, msg):
    """v13: thinking stays ON; a correct answer earns ``1 + lam * s`` where s rewards fitting the step's thinking budget
    (tight when the step is solved without thinking, the Stage 2 level when it is not); a wrong answer scores 0, so it
    always ranks below every correct one. Plus the reply-length term on message steps (also 0 when wrong)."""
    v = self.v11
    bc = v["budget"]
    n = max(1, len(correct))
    think = [think_tokens(m, self.close_id) for m in logs]
    agent = [str(i.get("label") or "").startswith("toolcall:") for i in info]
    trace = [i.get("trace_tokens") for i in info]
    call = [a and not m for a, m in zip(agent, msg)]
    dup = [False] * len(correct)
    if v.get("dup_call"):  # v14: a call repeated from an earlier turn (not the expected action) scores 0
        from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import duplicate_call

        dup = [bool(c) and duplicate_call(i.get("label"), x, i.get("prior_calls")) for c, i, x in zip(call, info, replies)]
        correct = [0.0 if d else c for c, d in zip(correct, dup)]
        speed_ok = [0.0 if d else o for o, d in zip(speed_ok, dup)]
    pt_cfg = v.get("pre_tool") or {}
    vfirst = [bool(c) and i.get("pre_tool") is True and i.get("first_call") is True for c, i in zip(call, info)]
    vfirst_msg = [bool(a) and bool(m) and i.get("pre_tool") is True and i.get("first_call") is True
                  for a, m, i in zip(agent, msg, info)]  # v17.2: first-step replies in voice mode
    s, used = budget_scores(think, agent, msg, g, speed, speed_ok, bc, trace, vfirst, vfirst_msg)
    lam = float(bc.get("lam", 0.5))
    named = {}
    rl = v.get("reply_len") or {}
    if rl.get("bonus"):  # v14: the reply budget sits inside the correctness bonus, paid only if the facts are kept
        cover = float(rl.get("cover", 0.75))
        ok = [float(c >= cover) for c in correct]
        target = [int(rl.get("words_voice", rl.get("words", 35))) if i.get("pre_tool") else int(rl.get("words", 35))
                  for i in info]  # v15: voice-mode rows (instruction in the prompt) get their own spoken budget
        named["reply"] = reply_len_rewards(replies, msg, ok, target)
        lr = float(rl.get("lam", 0.5))
        r = [float(c) * (1.0 + lam * x + lr * y) for c, x, y in zip(correct, s, named["reply"])]
    else:
        r = [float(c) * (1.0 + lam * x) for c, x in zip(correct, s)]
        if rl:
            named["reply"] = reply_len_rewards(replies, msg, speed_ok, int(rl.get("words", 60)))
            w = float(rl.get("w", 0.2))
            r = [a + w * b for a, b in zip(r, named["reply"])]
    if v.get("pre_tool"):  # speak-before-tools on instructed rows; no text before calls elsewhere (0 when wrong)
        want = [i.get("pre_tool") for i in info]
        nat = bool(v["pre_tool"].get("natural"))  # v15: lead-in only on the first call of a turn, never an echo
        named["pre"] = pre_tool_rewards(replies, call, want, speed_ok, int(v["pre_tool"].get("max_words", 30)),
                                        [i.get("first_call") for i in info] if nat else None,
                                        [i.get("earlier_lines") for i in info] if nat else None,
                                        neutral=bool(pt_cfg.get("neutral")), no_claims=bool(pt_cfg.get("no_claims")))
        w = float(v["pre_tool"].get("w", 0.3))
        r = [a + w * b for a, b in zip(r, named["pre"])]
    empty = [a and not (x or "").strip() for a, x in zip(agent, replies)]  # closed the thinking, then said and did nothing
    if v.get("empty_penalty"):  # v16 RL: an empty agent reply ranks below every other outcome
        r = [-float(v["empty_penalty"]) if e else x for x, e in zip(r, empty)]
    adv = batch_normalized(group_normalized(r, self.group, self.eps).float(), self.eps)
    self.nt_forced = None
    tool = [a and not m for a, m in zip(agent, msg)]

    def rate(xs, sel):
        k = sum(sel)
        return sum(x for x, s_ in zip(xs, sel) if s_) / k if k else 0.0

    within = [t <= b for t, b in zip(think, used)]
    skipped = [t < int(bc.get("min_think", 4)) for t in think]
    m = {
        "anchored/b13_budget_tool": rate(used, tool),
        "anchored/b13_budget_msg": rate(used, msg),
        "anchored/b13_within_tool": rate(within, tool),
        "anchored/b13_within_msg": rate(within, msg),
        "anchored/b13_skip_agent": rate(skipped, agent),
        "anchored/b13_skip_reason": rate(skipped, [not a for a in agent]),
        "anchored/b13_acc_agent": rate(correct, agent),
        "anchored/b13_acc_reason": rate(correct, [not a for a in agent]),
        "anchored/msg_reply_words": rate([words(x) for x in replies], msg),
        "anchored/reward_mean": sum(r) / n,
    }
    if v.get("dup_call"):
        m["anchored/b14_dup_call"] = rate(dup, call)
    m["anchored/b16_empty_agent"] = rate(empty, agent)
    if pt_cfg:  # v16 RL voice metrics: true first-call lead-in rate, talk between chained voice calls, first-step thinking
        talk = [bool(preamble(x)) for x in replies]
        vchain = [bool(c) and i.get("pre_tool") is True and i.get("first_call") is False for c, i in zip(call, info)]
        m["anchored/b16_lead_first"] = rate(talk, vfirst)
        m["anchored/b16_talk_chain"] = rate(talk, vchain)
        m["anchored/b16_think_vfirst"] = rate(think, vfirst)
    if bc.get("reason_exempt_trace"):  # v16: share of reasoning rollouts scored on correctness only (long own thinking)
        ex = float(bc["reason_exempt_trace"])
        m["anchored/b16_reason_exempt"] = rate([bool(t) and float(t) >= ex for t in trace], [not a for a in agent])
        m["anchored/b16_think_reason"] = rate(think, [not a for a in agent])
    if "reply" in named:
        m["anchored/b14_reply_ok"] = rate([y > 0 for y in named["reply"]], msg)
    if "pre" in named:
        want = [i.get("pre_tool") for i in info]
        m["anchored/pre_ok_instr"] = rate([x > 0 for x in named["pre"]], [c and w_ is True and o >= 1 for c, w_, o in zip(call, want, speed_ok)])
        m["anchored/pre_any_text_plain"] = rate([bool(preamble(x)) for x in replies], [c and w_ is False for c, w_ in zip(call, want)])
    return adv, m


def _v11d_advantages(self, logs, info, replies, correct, speed, speed_ok, g, msg, forced, free, nt_all):
    """v11d correctness-first reward (see correctness_first_rewards): one scalar per rollout, normalised once per
    group (GRPO) then z-scored over the batch. Forced no-think rollouts only learn where skipping is safe (elsewhere,
    and when wrong, their advantage is 0), so the skip is never reinforced at an accuracy cost."""
    v = self.v11
    ntc = v.get("nothink") or {}
    n = max(1, len(correct))
    call = [str(i.get("label") or "").startswith("toolcall:") and not m for i, m in zip(info, msg)]
    safe = nothink_safe_groups(correct, nt_all, g, self.group, float(ntc.get("margin", 0.05)),
                               float(ntc.get("g_safe", 0.75)))  # fmt: skip
    if ntc.get("skip_rows") == "agent":  # v11e: skipping is only ever rewarded on agent (next-action) rows
        safe = [s and str(i.get("label") or "").startswith("toolcall:") for s, i in zip(safe, info)]
    extras, extra_w, named = [], [], {}
    if v.get("reply_len"):
        named["reply"] = reply_len_rewards(replies, msg, speed_ok, int(v["reply_len"].get("words", 50)))
        extras.append(named["reply"]); extra_w.append(float(v["reply_len"].get("w", 0.2)))
    if v.get("pre_tool"):
        want = [i.get("pre_tool") for i in info]
        named["pre"] = pre_tool_rewards(replies, call, want, speed_ok, int(v["pre_tool"].get("max_words", 30)))
        extras.append(named["pre"]); extra_w.append(float(v["pre_tool"].get("w", 0.3)))
    r = correctness_first_rewards(correct, nt_all, safe, speed, g, float(ntc.get("lam", 0.5)), extras, extra_w,
                                  float(ntc.get("wrong_skip", 0.0)))  # fmt: skip
    adv = batch_normalized(group_normalized(r, self.group, self.eps).float(), self.eps)
    hold = [f and (not s or a < 0) for f, s, a in zip(forced, safe, adv.tolist())]
    neg_forced = sum(f and a < 0 for f, a in zip(forced, adv.tolist()))
    adv = torch.where(torch.as_tensor(hold), torch.zeros_like(adv), adv)
    self.nt_forced = torch.tensor([float(f) for f in forced], dtype=torch.float32)
    agent = [str(i.get("label") or "").startswith("toolcall:") for i in info]

    def rate(xs, sel):
        k = sum(sel)
        return sum(x for x, s in zip(xs, sel) if s) / k if k else 0.0

    unforced = [not f for f in forced]
    groups = max(1, n // self.group)
    m = {
        "anchored/nt_forced_share": sum(forced) / n,
        "anchored/nt_free_agent": rate(free, [a and u for a, u in zip(agent, unforced)]),
        "anchored/nt_free_reason": rate(free, [not a and u for a, u in zip(agent, unforced)]),
        "anchored/nt_acc_forced": rate(correct, forced),
        "anchored/nt_acc_free": rate(correct, free),
        "anchored/nt_acc_think": rate(correct, [not x for x in nt_all]),
        "anchored/nt_forced_negative": neg_forced / n,
        "anchored/nt_safe_groups": sum(safe[i] for i in range(0, len(safe), self.group)) / groups,
        "anchored/nt_safe_agent": rate(safe, agent),
        "anchored/nt_safe_reason": rate(safe, [not a for a in agent]),
        "anchored/nt_speed_blocked": rate([not s for s in safe], nt_all),
        "anchored/msg_reply_words": rate([words(x) for x in replies], msg),
        "anchored/reward_mean": sum(r) / n,
    }
    if "pre" in named:
        want = [i.get("pre_tool") for i in info]
        m["anchored/pre_ok_instr"] = rate([x > 0 for x in named["pre"]], [c and w is True and o >= 1 for c, w, o in zip(call, want, speed_ok)])
        m["anchored/pre_ok_plain"] = rate([x > 0 for x in named["pre"]], [c and w is False and o >= 1 for c, w, o in zip(call, want, speed_ok)])
        m["anchored/pre_any_text_plain"] = rate([bool(preamble(x)) for x in replies], [c and w is False for c, w in zip(call, want)])
    return adv, m


GatedGDPOEstimator._v11_advantages = _v11_advantages_impl


class SelfDistillEstimator(_AnchoredEstimator):
    """Stage 1: GDPO on correctness plus the dense self-distillation term on every rollout.

    The teacher log-probs come from ``policy.get_reference_policy_logprobs`` on teacher-view inputs (set ``policy``
    after ``grpo.setup``). Stage 1 starts from a fresh adapter (``lora_B = 0``), so NeMo-RL's reference snapshot is
    the base model."""

    def __init__(
        self,
        group: int,
        beta: float = 0.5,
        clip: float = 3.0,
        center: bool = True,
        teacher_max_tokens: int | None = None,
        max_seq_len: int | None = None,
        pad_multiple: int = 1,
        pad_id: int = 0,
        eps: float = EPS,
    ):
        super().__init__(group, eps)
        self.beta, self.clip, self.center = beta, clip, center
        self.teacher_max_tokens, self.max_seq_len = teacher_max_tokens, max_seq_len
        self.pad_multiple, self.pad_id = max(1, pad_multiple), pad_id
        self.policy = None

    def views(self, repeated_batch: Any) -> list[list[int] | None]:
        """Per rollout, the teacher's input (teacher prefix + the student's generated tokens), or None."""
        out = []
        for info, log in zip(repeated_batch["extra_env_info"], repeated_batch["message_log"]):
            prefix = (info or {}).get("teacher_prefix_ids")
            if not prefix:
                out.append(None)
                continue
            view = list(prefix) + generated_ids(log)
            too_long = (self.teacher_max_tokens and len(view) > self.teacher_max_tokens) or (
                self.max_seq_len and len(view) > self.max_seq_len
            )
            out.append(None if too_long else view)
        return out

    def teacher_logprobs(self, views: list[list[int] | None], gen_lens: list[int]) -> list[torch.Tensor | None]:
        """Teacher log-probs of each view's last ``gen_lens[i]`` tokens, in one reference-policy pass."""
        from nemo_rl.distributed.batched_data_dict import BatchedDataDict

        seqs = [v if v is not None else [self.pad_id] for v in views]
        width = max(len(s) for s in seqs)
        width = -(-width // self.pad_multiple) * self.pad_multiple
        ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
        token_mask = torch.zeros((len(seqs), width), dtype=torch.float32)
        for i, (s, n) in enumerate(zip(seqs, gen_lens)):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            if views[i] is not None:
                token_mask[i, len(s) - n : len(s)] = 1.0
        data = BatchedDataDict(
            {
                "input_ids": ids,
                "input_lengths": torch.tensor([len(s) for s in seqs], dtype=torch.int32),
                "token_mask": token_mask,
                "sample_mask": torch.ones(len(seqs), dtype=torch.float32),
            }
        )
        lp = self.policy.get_reference_policy_logprobs(data)["reference_logprobs"]
        return [
            lp[i, len(v) - n : len(v)].float() if v is not None else None
            for i, (v, n) in enumerate(zip(views, gen_lens))
        ]

    def compute_advantage(self, prompt_ids, rewards, mask, repeated_batch=None, logprobs_policy=None, **kwargs):
        check_groups(prompt_ids, self.group, repeated_batch)
        correct = [float(x) for x in rewards.tolist()]
        seq = correctness_advantages(correct, self.group, self.eps)
        out = self._expand(seq, mask).float()
        self.keep = None  # every rollout trains: the dense term gives signal also where a group scored alike
        logs = repeated_batch["message_log"]
        gens = [generated_ids(m) for m in logs]
        self._metrics({"anchored/acc": sum(correct) / max(1, len(correct)),
                       "anchored/gen_tokens": sum(map(len, gens)) / max(1, len(gens))})  # fmt: skip
        if not self.beta or self.policy is None or logprobs_policy is None:
            return out
        starts = [prompt_length(m) for m in logs]
        views = self.views(repeated_batch)
        teacher = self.teacher_logprobs(views, [len(x) for x in gens])
        student = [logprobs_policy[i, s : s + len(x)].float().cpu() for i, (s, x) in enumerate(zip(starts, gens))]
        token_adv = self_distill_token_advantages(seq, [t.cpu() if t is not None else None for t in teacher], student,
                                                  self.beta, self.clip, self.center)  # fmt: skip
        gap, n_known = 0.0, 0
        for i, (s, a) in enumerate(zip(starts, token_adv)):
            out[i, s : s + len(a)] = a.to(out.device)
            if teacher[i] is not None:
                d = teacher[i].cpu() - student[i]
                d = d[torch.isfinite(d)]
                gap, n_known = gap + float(d.sum()), n_known + int(d.numel())
        n_tok = sum(len(x) for x in gens)
        self._metrics({
            "anchored/teacher_gap": gap / max(1, n_known),
            "anchored/teacher_cover": n_known / max(1, n_tok),
            "anchored/teacher_views": sum(v is not None for v in views) / max(1, len(views)),
        })  # fmt: skip
        return out
