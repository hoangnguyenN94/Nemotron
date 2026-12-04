# Multilingual Reasoning Evaluation

Run the Native-reasoning benchmarks against a model that is already hosted, then score think-language L2 on the traces. These steps do not deploy the model.

| Benchmark | Step | Config | What you read |
|---|---|---|---|
| MGSM-vi / en | [`eval/mr_bench`](mr_bench/README.md) | `mgsm_vi`, `mgsm_en` | `metrics.json` → `accuracy`, `in_language_95_rate` |
| MMLU-ProX-vi / hi / en | `eval/mr_bench` | `mmlu_prox_vi`, `mmlu_prox_hi`, `mmlu_prox_en` | `accuracy` |
| PolyMath-vi / en, PluraMath-hi | `eval/mr_bench` | `polymath_vi`, `polymath_en`, `polymath_hi` | `official_dw_acc` |
| VMLU | `eval/mr_bench` | `vmlu` | `submission.csv` (public test has no gold; submit at https://vmlu.ai) |
| SEATau-vi | [`eval/mr_agent`](mr_agent/README.md) | `seatau_vi` | `metrics.json` → `pass1` |
| τ-bench 2.0 Hindi / English | `eval/mr_agent` | `tau2_hi`, `tau2_en` | `pass1` |
| BFCL-vi overall | [`eval/mr_bfcl`](mr_bfcl/README.md) | `bfcl_vi` | `overall_acc` |
| Think-language L2 | [`eval/mr_l2`](mr_l2/README.md) | `default` | `in_language_95_rate` |
| Reasoning efficiency, thinking on/off, en/vi/hi | [`eval/multilingual_eff`](multilingual_eff/README.md) | `default`, `smoke` | accuracy and output tokens |

Catalog lm-eval numbers (a different prompt and scorer) stay on [`eval/model_eval`](model_eval/README.md). Do not mix them with the numbers above. [`eval/multilingual_eff`](multilingual_eff/README.md) is the reasoning-efficiency step (accuracy and output tokens, thinking on and off). It is a separate run from the benches in this guide.

## Before a live run

Host the checkpoint with an OpenAI-compatible `/v1` endpoint and thinking enabled. Direct mode never starts the server.

```bash
export EVAL_ENDPOINT_URL=https://<host>/v1
export EVAL_MODEL_HANDLE=<served-model-name>
export NVIDIA_API_KEY=<token>          # or set api_key_name and that variable
export HF_TOKEN=<token>                # gated Hub sets only (MILU-1.5)
```

`eval/mr_agent` also needs `NGC_API_KEY` for the GPT-5.5 user simulator and `git` plus `uv` on `PATH`. `eval/mr_bfcl` needs EvalScope with the BFCL extra. Web-search BFCL splits run only when `SERPAPI_API_KEY` is set.

Smoke every step before a full run. Tiny configs are plumbing checks, not quality numbers.

```bash
uv run nemotron steps run eval/mr_bench -c tiny --dry-run
uv run nemotron steps run eval/mr_agent -c tiny --dry-run
uv run nemotron steps run eval/mr_bfcl -c tiny --dry-run
uv run nemotron steps run eval/mr_l2 -c tiny --dry-run
```

## Generate and score a bench

`eval/mr_bench` downloads the dataset into `data_root`, calls the endpoint, and writes `traces.jsonl` plus `metrics.json`. Named configs set the language, prompt, thinking flag, and token budget. CLI keys override the YAML.

```bash
uv run nemotron steps run eval/mr_bench -c mgsm_vi \
  output_dir=$EVAL_RESULTS_DIR/mgsm_vi

uv run nemotron steps run eval/mr_bench -c mmlu_prox_vi \
  output_dir=$EVAL_RESULTS_DIR/mmlu_prox_vi

uv run nemotron steps run eval/mr_bench -c polymath_vi \
  output_dir=$EVAL_RESULTS_DIR/polymath_vi

uv run nemotron steps run eval/mr_bench -c vmlu \
  output_dir=$EVAL_RESULTS_DIR/vmlu
```

Add `max_samples=20` for a short live check. `max_samples=0` is the full split.

| Config | Prompt | Decode stored in that config |
|---|---|---|
| `mgsm_vi` | contract, answer prefix `Đáp án` | thinking on, 8192, T=1.0, top_p=0.95 |
| `mmlu_prox_vi` | official 5-shot | thinking on, 8192, T=0. Stops on `Q:` and `Câu hỏi:` |
| `polymath_vi` | official PolyMath | thinking on, 32768, T=0.6, top_k=20 |
| `vmlu` | `vmlu-leaderboard` | thinking on, 8192, T=1.0, top_p=0.95 |
| `mgsm_en`, `mmlu_prox_en`, `polymath_en`, `polymath_hi` | same family as the `vi` twin | token budget and thinking come from the prompt style when the YAML omits them: MMLU-ProX 2048 with thinking off, PolyMath 65536, other contract benches 32768 |

Hindi and English twins: `gsm8k_hi`, `gsm8k_en`, `mmlu_prox_hi`, `milu_1_5`, `ifeval`, `m_arena_hard_vi`, `m_arena_hard_hi`. IFEval prompt-level strict accuracy stays on `eval/model_eval`. m-ArenaHard writes generations only; the pairwise judge is a separate step.

`mode=free` (the default) does not prefill a thinking prefix. `mode=forced` prefills the opener for the bench language:

| Language | Opener |
|---|---|
| vi | `Đây là quá trình suy nghĩ để giải quyết vấn đề:` |
| hi | `यह समस्या को हल करने की विचार प्रक्रिया है:` |
| th, ko, ja, zh, id | the same sentence in that language (`FORCED_OPENERS`) |

There is no built-in English opener. Pass `thinking_prefix=...` when an English run needs one. `vllm_prefill=true` is vLLM-only; NIM and OpenAI reject `continue_final_message`.

```bash
uv run nemotron steps run eval/mr_bench -c mgsm_vi mode=free
uv run nemotron steps run eval/mr_bench -c mgsm_vi mode=forced vllm_prefill=true
```

`metrics.json` fields:

- `accuracy` — exact match after the bench parser. VMLU stays empty until the CSV is scored externally.
- `official_dw_acc` — PolyMath difficulty-weighted accuracy.
- `in_language_95_rate` — fraction of scored items whose thinking passes L2.
- `closed_rate` — fraction that closed the think block and produced a parseable answer.

## Agent benches

```bash
export NGC_API_KEY=<gpt-5.5-user-sim-token>

# SEATau-vi: airline, retail, telecom; scenario l2_interaction; 1 trial; agent 8192; concurrency 4
uv run nemotron steps run eval/mr_agent -c seatau_vi \
  output_dir=$EVAL_RESULTS_DIR/seatau_vi

# τ-bench 2.0: airline, retail, telecom, banking_knowledge, intake; 4 trials
uv run nemotron steps run eval/mr_agent -c tau2_hi
uv run nemotron steps run eval/mr_agent -c tau2_en
```

`num_trials=3` on SEATau is the three-trial override. `scenario=l2_domain` switches SEATau to the all-Vietnamese domain setting. Intake uses `--elicitation-strategy scaffolded`. Forced mode uses the same openers as `eval/mr_bench`. `tau2_en` has no built-in prefix; set `thinking_prefix` if you need one.

Read `pass1` in `metrics.json`. `cs_overlap_pass1` is the airline/retail/telecom slice. SEATau may also report `language_correctness` from its own FastText check.

## BFCL-vi overall

```bash
uv run nemotron steps run eval/mr_bfcl -c bfcl_vi \
  output_dir=$EVAL_RESULTS_DIR/bfcl_vi

uv run nemotron steps run eval/mr_bfcl -c bfcl_vi mode=forced
```

The config is thinking on, T=1.0, top_p=0.95, 8192, batch 8, timeout 600, `language: vi`. Read `overall_acc` from EvalScope `OVERALL`. `live_relevance` is reported separately and is not inside that overall number.

## L2 score

L2 (`in_language_95`) is the word-weighted share of thinking that stays in the target language. An item passes when the share is at least **0.95**. Accuracy does not depend on L2.

`eval/mr_bench` already writes `in_language_95_rate` into its own `metrics.json`. Run `eval/mr_l2` when you want to rescore an existing `traces.jsonl` (after a detector change, or on traces from another job) without calling the model again.

```bash
uv run nemotron steps run eval/mr_l2 -c default \
  input=$EVAL_RESULTS_DIR/mgsm_vi/traces.jsonl \
  output_dir=$EVAL_RESULTS_DIR/mgsm_vi/l2 \
  thinking_language_target=vi
```

`input` may be the JSONL file or a directory that contains `traces.jsonl`. Each row needs `raw_output` (`<think>…</think>` plus the answer) or both `thinking` and `answer_span`. Set `thinking_language_target` to the language you are measuring (`vi`, `hi`, `en`, `th`, `ko`, `ja`, `zh`, `id`). A row that already carries `thinking_language_target`, `prompt_language`, or a source name with that code uses that language first.

```bash
# Hindi traces
uv run nemotron steps run eval/mr_l2 -c default \
  input=$EVAL_RESULTS_DIR/gsm8k_hi/traces.jsonl \
  thinking_language_target=hi \
  requested_answer_language=hi
```

`max_samples=20` scores a prefix of the file. `dry_run=true` only counts rows.

Outputs in `output_dir`:

| File | Contents |
|---|---|
| `metrics.json` | `in_language_95_rate`, share buckets, per-source rates |
| `scored.jsonl` | every row plus `thinking_lang_share`, `in_language_95`, `answer_language`, `l2_primary` |
| `analysis.json` | fail-mode counts and a few leak snippets |
| `l2_fails.jsonl` | rows under 0.95 |

How a row is scored:

1. Split the think block into sentences. Fenced code blocks are removed first.
2. Drop maths, bare code, MCQ option recap, and text copied from the question or options. Those spans are not a language and do not enter the denominator. A trace that is only maths or code still passes L2. An empty think block fails.
3. FastText `lid.176` labels what remains. The model is downloaded once to `~/.cache/nemotron/fasttext/lid.176.bin`. Set `FASTTEXT_LID_MODEL` to use another file. The package is `fasttext-wheel`. If it is missing, detection falls back to Unicode script and then a Latin word list.
4. `thinking_lang_share` is the word mass in the target language divided by the word mass that received a language label. A quoted English question is `en` unless it is an exact copy of the question text, in which case it is dropped. A formula inside a sentence is removed and the surrounding words are labeled.

`l2_primary` on a failure:

| Label | Meaning |
|---|---|
| `english_cot` | the scored remainder is English |
| `english_closer` | most of the trace matches, and a short English tail pulls it under 0.95 |
| `mixed_share` | more than one language, share in `[0.5, 0.95)` |
| `other_lang` | a non-target language other than English |
| `loop` | the think block repeats |

Read `analysis.json` before treating a low L2 as a full switch of reasoning language. On MMLU-ProX and VMLU the usual cause is an option recap, a formula, or a short English closer.

Answer language is separate. A numeric answer, a LaTeX answer, and a lone MCQ letter are exempt. Other answer text is labeled with the same detector and compared to `requested_answer_language`.

## Guardrails

- Do not compare a tiny or `max_samples` run with a full split.
- Do not compare `eval/mr_bench` with `eval/model_eval` on the same bench name. The prompts differ.
- Do not put API keys in YAML. Store the variable name only.
- Do not send `vllm_prefill=true` to NIM or OpenAI.
- Do not clip τ-bench to SEATau's three domains, and do not apply the SEATau 8192 cap to τ-bench.
- Do not compare L2 numbers across different strip or detector revisions.
