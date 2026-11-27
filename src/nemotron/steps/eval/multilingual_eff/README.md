# Multilingual Reasoning-Efficiency Eval

This step measures what a reasoning model costs in the customer's language, and what it loses with thinking off.
It reports accuracy and mean output tokens, thinking ON and OFF, in English, Vietnamese and Hindi. The step runs
against an endpoint you host, as a CPU job. The model is served elsewhere.

It is the eval for [`rl/nemo_rl/anchored_rlvr`](../../rl/nemo_rl/anchored_rlvr/README.md). Run it on the base model
first, then on every trained checkpoint with the same setup. [REFERENCE.md](REFERENCE.md) has the released-model
numbers.

## Suite

There are six capabilities per language. Each target-language benchmark is paired with English on the same items
wherever a parallel set exists:

| Capability | Vietnamese | Hindi | English reference | Family |
|---|---|---|---|---|
| Grade-school maths | MGSM-vi | GSM8K-hi | MGSM-en, GSM8K-en | `mgsm`, `gsm8k` |
| Hard maths | PolyMath-vi | PluraMath-hi | PolyMath-en (same 500 items) | `polymath`, `pluramath` |
| General knowledge | MMLU-ProX-vi | MMLU-ProX-hi | MMLU-ProX-en | `mmluprox` |
| Local knowledge | VMLU (validation, VMLU's own prompt) | MILU | – | `vmlu`, `milu` |
| Open-ended quality | m-ArenaHard-vi | m-ArenaHard-hi | m-ArenaHard-en | `arenahard` |
| Agent tasks | SEATau-vi | τ-bench 2.0 hi | τ-bench 2.0 en | `agentic` |

- **Thinking ON / OFF:** controlled by the chat template's `enable_thinking`. Every prompt is rendered with
  `target.tokenizer`'s template and sent raw to `/v1/completions`, so no server default changes the mode.
- **Scoring:** only the answer after the end-of-thinking marker is scored. Output tokens include the thinking.
- **m-ArenaHard:** each thinking-OFF answer is judged against the same model's thinking-ON answer, in both orders.
  50% means no quality loss.
- **τ-bench 2.0 / SEATau:** scored as pass^1 over all simulations. Simulations that end in errors count as failed.
  `summary.json` also gives `acc_clean`, the score without them, and `n_errored`.

## Run

Serve the model with vLLM. For agent tasks, also serve a chat endpoint with a tool-call parser and a reasoning
parser. Then:

```bash
# 5 items per task, no judge: check the plumbing and read a few samples
uv run nemotron steps run eval/multilingual_eff -c smoke \
  target.url=https://<endpoint> target.model_id=<served name> \
  target.tokenizer=<hf repo> target.revision=<sha> target.api_key_env=ENDPOINT_TOKEN \
  output_dir=/<durable>/mleff/<model>

# full suite on released Lightning-30B (tokenizer, revision and label preset)
uv run nemotron steps run eval/multilingual_eff -c lightning30b \
  target.url=https://<endpoint> output_dir=/<durable>/mleff/lit30b

# add agent tasks
uv run nemotron steps run eval/multilingual_eff -c lightning30b \
  'families=[mgsm,gsm8k,polymath,pluramath,mmluprox,vmlu,milu,arenahard,agentic]' \
  agentic.agent.url=https://<tool-call endpoint>/v1 agentic.user_llm.url=https://<user-simulator endpoint>/v1 \
  target.url=https://<endpoint> output_dir=/<durable>/mleff/lit30b
```

Use `dry_run=true` to print the lm-eval and `tau2` commands without running them. Requirements:

- **m-ArenaHard judge:** `judge.api_key_env` must name a variable that holds the judge key. Set
  `judge.enabled=false` to skip judging.
- **Agent tasks:** need `git` and `uv` on the job. Both benchmarks are cloned at pinned commits into
  `agentic.workdir`.

## Outputs

- `<output_dir>/<family>/`: lm-eval results and the logged samples, with raw generations including the thinking.
- `summary.json`: three parts.
  - `tasks`: per task, `acc`, `parsed`, `think_closed`, `out_tok`, `think_tok`, `out_p95`, and `ans_lang` when
    `scoring.lid_model` is set.
  - `table`: language → benchmark → thinking condition.
  - `arenahard` and `agentic` results.
- `summary.md`: the same table as REFERENCE.md. Rows are language → benchmark, columns are thinking OFF / ON, and each
  cell is `accuracy (mean output tokens)`.

## Files

| File | Role |
|---|---|
| `suite.py` | Benchmark families, datasets, languages; the single source for the task files |
| `generate_tasks.py` | Writes `tasks/mleff_*.yaml` from `suite.py` (committed; a test keeps them in sync) |
| `tasks/utils.py` | Prompt rendering, dataset processing, answer parsing and scoring for lm-eval |
| `scoring.py` | Output tokens and answer language from the logged samples |
| `arena_judge.py` | m-ArenaHard pairwise judge (resumable cache next to the samples) |
| `agentic.py` | τ-bench 2.0 / SEATau checkout, run and summary |
| `runner.py` | The step: lm-eval → scoring → judge → agent tasks → summary |

## Guardrails

- **Don't compare runs with different setups.** Tokenizer revision, sampling, `max_gen_toks`, judge and user
  simulator must all match. Token counts move with all of them.
- **Never set `think_end_token` or `skip_special_tokens=True`.** The end-of-thinking marker must survive in the
  logged generation, or thinking and answer can't be split.
- **Check before reading accuracy.**
  - Low `think_closed` with thinking ON means generations ran out of tokens.
  - Low `parsed` means answers aren't in the expected format, often because the chat template is wrong.
- **Don't read a † agent cell as a model score.** It marks ≥ 10% errored simulations. Fix serving first.
- **Don't put endpoint or judge tokens in YAML.** Set `*_api_key_env` to the variable's name.
