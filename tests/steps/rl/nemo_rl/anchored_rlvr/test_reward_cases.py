# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Reward edge cases: no think close, truncated, end of turn inside thinking, correct-long / correct-short, wrong,
plus the prompt rendering of the data processor."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import advantage as adv  # noqa: E402
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import env as anchored_env  # noqa: E402
from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin import processor as proc  # noqa: E402
from tests.steps.rl.nemo_rl.anchored_rlvr.fakes import CharTokenizer  # noqa: E402

TOK = CharTokenizer("nemotron_h")
CLOSE, EOT = proc.special_ids(TOK, "nemotron_h")
ROW = {"id": "p0", "label": "42", "L_off": 100.0, "g": 1.0}
KW = {"close_text": "</think>", "eot_text": "<|im_end|>"}


def on(text: str) -> float:
    """c of a thinking-ON generation, as decoded with the close and the end of turn visible."""
    return anchored_env.score_reply(ROW, anchored_env.reply_of(text, thinking=True, **KW))


def off(text: str) -> float:
    return anchored_env.score_reply(ROW, anchored_env.reply_of(text, thinking=False, **KW))


def log(*turns: tuple[str, str]) -> list[dict]:
    return [{"role": "user", "content": "q"}] + [{"role": r, "content": c} for r, c in turns]


def test_special_ids_are_close_and_end_of_turn() -> None:
    assert TOK.decode([CLOSE]) == "</think>" and TOK.decode([EOT]) == "<|im_end|>"


def test_correct_reply_after_close() -> None:
    assert on("Compute 6*7 = 42.</think>The answer is \\boxed{42}.<|im_end|>") == 1.0


def test_no_close_no_reply() -> None:
    assert on("6*7 = 42 so \\boxed{42} and I keep thinking") == 0.0


def test_end_of_turn_inside_thinking_scores_zero() -> None:
    assert on("6*7 = 42 \\boxed{42}<|im_end|></think>\\boxed{42}") == 0.0


def test_truncated_reply_is_scored_as_it_stands() -> None:
    assert on("ok</think>So \\boxed{42} and more text that got cut") == 1.0
    assert on("ok</think>So \\boxed{4") == 0.0


def test_wrong_reply() -> None:
    assert on("hmm</think>\\boxed{41}<|im_end|>") == 0.0


def test_only_the_reply_is_scored_not_the_thinking() -> None:
    assert on("maybe \\boxed{42}</think>\\boxed{40}<|im_end|>") == 0.0
    assert on("maybe \\boxed{40}</think>\\boxed{42}<|im_end|>") == 1.0


def test_stage1_off_scores_the_whole_generation_truncated_or_not() -> None:
    assert off("Since 6*7=42, \\boxed{42}<|im_end|>") == 1.0
    assert off("Since 6*7=42, \\boxed{42} and then") == 1.0
    assert off("Since 6*7=41, \\boxed{41}") == 0.0


def test_bare_short_reply_counts_as_answer() -> None:
    assert on("t</think>42<|im_end|>") == 1.0


# --- two-turn Stage-2 rollout (env.step_one) ----------------------------------------------------------------------


def test_turn1_closed_on_its_own_continues_with_no_observation() -> None:
    assert anchored_env.step_one(log(("assistant", "work</think>")), ROW, thinking=True, **KW) == (0.0, "")


def test_turn1_at_the_cap_forces_the_close() -> None:
    assert anchored_env.step_one(log(("assistant", "work \\boxed{42} still")), ROW, thinking=True, **KW) == (
        0.0,
        "</think>",
    )


def test_turn1_end_of_turn_inside_thinking_ends_unanswered() -> None:
    assert anchored_env.step_one(log(("assistant", "work \\boxed{42}<|im_end|>")), ROW, thinking=True, **KW) == (
        0.0,
        None,
    )


def test_turn2_reply_scored_after_own_or_forced_close() -> None:
    own = log(("assistant", "work</think>"), ("environment", ""), ("assistant", "\\boxed{42}<|im_end|>"))
    forced = log(("assistant", "long work"), ("environment", "</think>"), ("assistant", "\\boxed{42}<|im_end|>"))
    wrong = log(("assistant", "long work"), ("environment", "</think>"), ("assistant", "\\boxed{7}<|im_end|>"))
    assert anchored_env.step_one(own, ROW, thinking=True, **KW) == (1.0, None)
    assert anchored_env.step_one(forced, ROW, thinking=True, **KW) == (1.0, None)
    assert anchored_env.step_one(wrong, ROW, thinking=True, **KW) == (0.0, None)


def test_turn1_with_the_whole_reply_ends_at_once() -> None:
    one = log(("assistant", "w</think>\\boxed{42}<|im_end|>"))
    assert anchored_env.step_one(one, ROW, thinking=True, **KW) == (1.0, None)


def test_stage1_single_turn() -> None:
    assert anchored_env.step_one(log(("assistant", "\\boxed{42}<|im_end|>")), ROW, thinking=False, **KW) == (1.0, None)


def test_speed_correct_short_full_credit_correct_long_partial_wrong_zero() -> None:
    l_off = [100.0, 100.0, 100.0, 100.0]
    gen_tokens = [50, 99, 399, 50]
    correct = [1.0, 1.0, 1.0, 0.0]
    speed = adv.speed_rewards(correct, gen_tokens, l_off)
    assert speed == [1.0, 1.0, 100.0 / 400.0, 0.0]


def test_length_counts_every_turn_and_the_forced_close() -> None:
    t1, t2 = TOK("long work").input_ids, TOK("\\boxed{42}<|im_end|>").input_ids
    forced = [
        {"role": "user", "token_ids": torch.tensor([1, 2])},
        {"role": "assistant", "token_ids": torch.tensor(t1)},
        {"role": "environment", "token_ids": torch.tensor([CLOSE])},
        {"role": "assistant", "token_ids": torch.tensor(t2)},
    ]
    assert adv.generated_ids(forced) == t1 + [CLOSE] + t2 and adv.prompt_length(forced) == 2
    assert adv.close_counts(forced, CLOSE) == (False, True)
    own = [forced[0], {"role": "assistant", "token_ids": torch.tensor(t1 + [CLOSE])},
           {"role": "environment", "token_ids": torch.zeros(0, dtype=torch.long)}, forced[3]]  # fmt: skip
    assert len(adv.generated_ids(own)) == len(t1) + 1 + len(t2)
    assert adv.close_counts(own, CLOSE) == (True, False)


# --- processor --------------------------------------------------------------------------------------------------


MESSAGES = [{"role": "user", "content": "What is 6*7?"}]


@pytest.mark.parametrize("family", ["nemotron_h", "qwen3_5", "gemma4", "qwen3"])
def test_prompts_and_teacher_prefix(family: str) -> None:
    tok = CharTokenizer({"qwen3_5": "qwen3"}.get(family, family))
    lay = proc.LAYOUTS[family]
    off_ids = proc.prompt_ids(tok, MESSAGES, thinking=False, family=family)
    on_ids = proc.prompt_ids(tok, MESSAGES, thinking=True, family=family)
    on_text = tok.apply_chat_template(MESSAGES, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    off_text = tok.apply_chat_template(MESSAGES, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert off_ids == tok(off_text).input_ids
    assert on_ids == tok(on_text + lay.teacher_open).input_ids
    prefix = proc.teacher_prefix_ids(tok, MESSAGES, "6*7=42", family=family)
    assert prefix == on_ids + tok("6*7=42").input_ids + tok(lay.think_close).input_ids


def test_processor_datum_spec() -> None:
    datum = {
        "messages": MESSAGES,
        "id": "p0",
        "label": "42",
        "domain": "math",
        "L_off": 12.5,
        "g": 0.25,
        "trace": "6*7=42",
        "task_name": "t",
    }
    s1 = proc.anchored_processor(datum, None, TOK, 4096, 3, stage=1, family="nemotron_h")
    assert s1["extra_env_info"]["teacher_prefix_ids"] == proc.teacher_prefix_ids(
        TOK, MESSAGES, "6*7=42", family="nemotron_h"
    )
    assert s1["message_log"][0]["token_ids"].tolist() == proc.prompt_ids(
        TOK, MESSAGES, thinking=False, family="nemotron_h"
    )
    assert s1["loss_multiplier"] == 1.0 and s1["idx"] == 3 and s1["task_name"] == "t"
    s2 = proc.anchored_processor(datum, None, TOK, 4096, 3, stage=2, family="nemotron_h")
    assert "teacher_prefix_ids" not in s2["extra_env_info"]
    assert {k: s2["extra_env_info"][k] for k in ("id", "label", "L_off", "g")} == {
        "id": "p0",
        "label": "42",
        "L_off": 12.5,
        "g": 0.25,
    }
    short = proc.anchored_processor(datum, None, TOK, 8, 0, stage=2, family="nemotron_h")
    assert short["loss_multiplier"] == 0.0 and len(short["message_log"][0]["token_ids"]) <= 8
