from __future__ import annotations

from native_reasoning.eval.constants import SAMPLING, TOKEN_BUDGET

SOURCE = "gsm8k_train_vi"
SOURCE_SPLIT = "train"
SPLIT = "eligible-train"
TASK = "numeric"
PROMPT_LANGUAGE = "vi"
DOMAIN = "grade-school"
LICENSE = "MIT (openai/gsm8k); Vietnamese translation generated in-repo"
PROVENANCE_REPO = "openai/gsm8k"
PARSER_VERSION = "w11-numeric-1"
HINT_STRATEGY = "A"
HINT_HEADER = "Gợi ý:"

VOTE_ATTEMPTS = 8
VOTE_SEEDS = tuple(range(8))
VOTE_THRESHOLD = 6
VOTE_MAX_TOKENS = 8192
HINT_THINK_MAX_CHARS = 2800
HINT_MAX_CANDIDATES = 4
YIELD_GATE = 0.50
JACCARD_DUP = 0.90
COPY_WINDOW = 8

GSM8K_TRAIN_N = 7473
GSM8K_TEST_N = 1319
GSM8K_TRAIN_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/train.jsonl"
)
GSM8K_TEST_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
# 1:1 Vietnamese of openai/gsm8k train+test in original order (Natalia … Janet).
VI_GSM8K_REPO = "longhoang06/Vi-GSM8K"
VI_GSM8K_PARQUET = "data/train-00000-of-00001-f9ac5acd71a5a736.parquet"
VI_GSM8K_URL = f"https://huggingface.co/datasets/{VI_GSM8K_REPO}/resolve/main/{VI_GSM8K_PARQUET}"
GSM8K_VI_LICENSE = "MIT (openai/gsm8k); Vietnamese translation longhoang06/Vi-GSM8K"

LABEL_SAMPLING = dict(SAMPLING)
TRANSLATE_SAMPLING: dict[str, float | int] = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 1024,
}
TRANSLATE_THINK_SAMPLING: dict[str, float | int] = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 8192,
}

NUMERIC_EVAL_SOURCES = (
    "mgsm_vi",
    "mgsm_en",
    "gsm8k_en",
    "gsm8k_hi",
    "polymath_vi",
)

QUESTION_TRANSLATE_PROMPT = (
    "Translate this grade-school math word problem from English to Vietnamese. "
    "Keep every number exactly. Keep names and the question meaning. "
    "Reply with the Vietnamese question only. No quotes, no commentary.\n\n"
    "{text}"
)

PROMPT_TRANSLATE_PROMPT = (
    "Translate the following problem from English to Vietnamese. "
    "Keep every number, formula, LaTeX, and option letter (A, B, C, ...) exactly. "
    "Keep names and the question meaning. "
    "Reply with the Vietnamese text only. No quotes, no commentary.\n\n"
    "{text}"
)

THINK_TRANSLATE_PROMPT = (
    "Translate this mathematical reasoning from English to Vietnamese. "
    "Write Vietnamese only. Do not leave English sentences. "
    "Keep every numeral as digits (for example 48, 24, 72), never spelled out. "
    "Keep every equation and arithmetic step exactly. "
    "Do not add a final-answer line or commentary. Reply with the Vietnamese reasoning only.\n\n"
    "{text}"
)

PROMPT_FIELDS = (
    "item_id",
    "source",
    "source_split",
    "split",
    "task",
    "domain",
    "difficulty",
    "question",
    "prompt_language",
    "license",
    "provenance",
    "path",
)

LABEL_FIELDS = (
    "item_id",
    "source",
    "split",
    "task",
    "parser_version",
    "model",
    "sampling_hash",
    "n_attempts",
    "n_parsed",
    "vote_counts",
    "label",
    "vote_n",
    "labeled",
    "unlabeled_reason",
    "attempt_ids",
    "english_success_proxy",
    "path",
)

GUIDED_FIELDS = (
    "item_id",
    "source",
    "split",
    "task",
    "prompt_language",
    "question",
    "label",
    "vote_n",
    "hint",
    "hint_strategy",
    "hint_source_seed",
    "unassisted_user",
    "guided_user",
    "path",
)

GATED_ARM = "approach1_gated"
GUIDED_ARM = "approach2_guided"
GATED_FIELDS = (
    "item_id",
    "source",
    "split",
    "task",
    "prompt_language",
    "question",
    "label",
    "unassisted_user",
    "path",
    "arm",
)

TOKEN_BUDGET_DEFAULT = TOKEN_BUDGET
