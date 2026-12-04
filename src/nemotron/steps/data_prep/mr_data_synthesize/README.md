# Native Reasoning Data Synthesis

Generate an English trace, translate it into Vietnamese, then drop rows that are still in the wrong language.

The Python package under this directory is the part of `native_reasoning` these scripts import. Keys are read from the environment. They are not stored in the step.

## Generation

`scripts/run_nemotron_rl_blend_vi.py` samples the Nemotron RL prompt pool (seed 42) and asks DeepSeek-V4.1-Flash for `original_thinking` and `original_output`. The question stays English. The prompt is taken from `responses_create_params.input` so the gold answer, the expected action, unit-test outputs, and later assistant turns stay out of the request.

```bash
python src/nemotron/steps/data_prep/mr_data_synthesize/step.py --stage generate
```

`NR_GEN_URLS` is the OpenAI-compatible endpoint list. `NR_TAKE_ALL=1` walks one source instead of the reservoir sample. Finished ids in `generate.jsonl` are skipped.

## Prepare

`scripts/filter_nemotron_multilingual_hi.py` keeps Hindi STEM rows from `nvidia/Nemotron-SFT-Multilingual-v2` and restores the English question and answer from `nvidia/Nemotron-Science-v1` when the reasoning trace matches. Math and code rows are not included, because that join does not recover their English question and answer.

```bash
python src/nemotron/steps/data_prep/mr_data_synthesize/step.py --stage prepare
```

## Translation

`scripts/run_nemotron_hi_vi_translate.py` translates three English fields separately with DeepSeek-V4.1-Flash. Thinking is off. A response that still returns `reasoning_content` is rejected. Temperature is `0`, `top_p` is `1`, and each call allows at most 8,192 tokens.

| English source | Vietnamese field |
| --- | --- |
| `original_question` | `question` |
| `original_thinking` | `thinking` |
| `original_output` | `output` |

`thinking` and `output` are translations of text that already exists. The model does not write a new solution. Text longer than 6,000 characters is split on blank lines. Numbers, LaTeX, code fences, and option labels must survive. One repair call is allowed. `Answer:` and `Trả lời:` are rewritten to `Đáp án:`.

```bash
python src/nemotron/steps/data_prep/mr_data_synthesize/step.py --stage translate
```

The blend translator is the same script's sibling path: `scripts/run_nemotron_rl_blend_vi.py --translate-only`. That path translates `original_thinking` and `original_output` and leaves the question in English.

## Post-process

`scripts/postprocess_nemotron_hi_vi.py` rewrites `translate.jsonl` in place. A row is removed when either of these is true:

- `question`, `thinking`, or `output` contains letters from a script that is not the target language. Greek letters in formulas stay. Chinese, Japanese, and Korean may keep Han characters when that script is the target.
- `question` is still mostly the source language. For English into Vietnamese, the English run must be at least 8 words with at least 3 function words, and English words must outnumber Vietnamese words. A short English instruction wrapped around a Vietnamese question stays.

Rejected rows are appended to `translate.rejected.jsonl` with `reject_reasons`. Later runs skip those ids.

```bash
python src/nemotron/steps/data_prep/mr_data_synthesize/step.py --stage postprocess \
  --input translate.jsonl \
  --rejected translate.rejected.jsonl \
  --target vi \
  --source en
```

## Layout

- `scripts/run_nemotron_rl_blend_vi.py` — generate, and the blend translation
- `scripts/filter_nemotron_multilingual_hi.py` — restore English question and answer
- `scripts/run_nemotron_hi_vi_translate.py` — English to Vietnamese translation
- `scripts/postprocess_nemotron_hi_vi.py` — language filter
- `scripts/submit_nemotron_rl_blend_vi.py`, `scripts/submit_nemotron_hi_vi_full.py` — Lepton job submitters
