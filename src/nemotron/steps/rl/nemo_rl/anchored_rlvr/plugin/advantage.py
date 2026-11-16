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


def speed_rewards(correct: Sequence[float], gen_tokens: Sequence[int], l_off: Sequence[float]) -> list[float]:
    """``c * min(1, L_off / L)`` per rollout, ``L = 1 + generated tokens`` (end of turn included when generated)."""
    steps = [1.0 + n for n in gen_tokens]
    return gate([min(1.0, t / s) for t, s in zip(l_off, steps)], correct)


AGENT_SIGNAL_KEYS = frozenset({"think_only", "partial", "msg_cover", "write_speed", "reply_speed", "msg_speed", "tool_speed"})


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
    - ``tool_speed`` scales it on every next-action step (0: no length reward on agent turns, so a model whose training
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
    return correct, speed_ok, speed_w, steps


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
                 kl_split: dict[str, Any] | None = None):  # fmt: skip
        super().__init__(group, eps)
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
            adv = signal_gdpo_advantages(correct, speed, g, self.group, self.w_correct, self.w_speed, self.eps)
            tool = [str(i.get("label") or "").startswith("toolcall:") for i in info]
            k = max(1, sum(tool))
            extra = {
                "anchored/tool_share": sum(tool) / n,
                "anchored/tool_acc": sum(c for c, t in zip(correct, tool) if t) / k,
                "anchored/tool_think_tokens": sum(x for x, t in zip(think, tool) if t) / k,
            }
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
