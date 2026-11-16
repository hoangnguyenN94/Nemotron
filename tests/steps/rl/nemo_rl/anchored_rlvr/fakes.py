# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""A character-level tokenizer with a few special tokens, standing in for the HF tokenizers in unit tests."""

from __future__ import annotations

SPECIAL = {
    "<|im_start|>": 100001,
    "<|im_end|>": 100002,
    "<think>": 100003,
    "</think>": 100004,
    "<|channel>": 100005,
    "<channel|>": 100006,
    "<turn|>": 100007,
    "<|turn>": 100008,
}
# which of them decode away with skip_special_tokens (as in the real tokenizers: <think>/</think> are kept)
SKIPPED = {"<|im_start|>", "<|im_end|>", "<|channel>", "<channel|>", "<turn|>", "<|turn>"}
ID_TO_SPECIAL = {v: k for k, v in SPECIAL.items()}


class Encoding(dict):
    @property
    def input_ids(self) -> list[int]:
        return self["input_ids"]


class CharTokenizer:
    pad_token_id = 0

    def __init__(self, family: str = "nemotron_h"):
        self.family = family

    def __call__(self, text: str, add_special_tokens: bool = False, **_) -> Encoding:
        ids, i = [], 0
        while i < len(text):
            for tok, tid in SPECIAL.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    break
            else:
                ids.append(ord(text[i]))
                i += 1
        return Encoding(input_ids=ids)

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for t in ids:
            t = int(t)
            if t in ID_TO_SPECIAL:
                if not (skip_special_tokens and ID_TO_SPECIAL[t] in SKIPPED):
                    out.append(ID_TO_SPECIAL[t])
            else:
                out.append(chr(t))
        return "".join(out)

    def convert_tokens_to_ids(self, token: str) -> int:
        return SPECIAL[token]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True, **_):
        body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if self.family == "gemma4":
            body = "".join(f"<|turn>{m['role']}\n{m['content']}<turn|>\n" for m in messages)
            return body + "<|turn>model\n" + ("" if enable_thinking else "<|channel>thought\n<channel|>")
        tail = "<|im_start|>assistant\n"
        if self.family == "nemotron_h":
            return body + tail + ("<think>\n" if enable_thinking else "<think></think>")
        return body + tail + ("" if enable_thinking else "<think>\n\n</think>\n\n")  # qwen3
