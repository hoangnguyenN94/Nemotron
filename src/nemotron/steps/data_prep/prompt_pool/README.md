# Prompt Pool

Use `data_prep/prompt_pool` to build the verifiable prompt set that `data_prep/self_harvest` (generate mode) samples
the policy model on: math, STEM multiple choice, instruction following, reasoning puzzles, competitive code and
next-action tool use, each with a reference the RL scorer can check. CPU only.

## Inputs And Outputs

- Consume Hugging Face dataset repos at pinned revisions (raw parquet / jsonl via `huggingface_hub`, no `datasets`),
  plus optional local files (τ²-bench tool list, agent-benchmark task files).
- Produce under `output_dir`:
  - `prompts.jsonl`: one `{id, source, domain, messages, reference, meta}` per prompt (tool-use rows add `tools`).
    `reference` is a short answer, `ifeval:{json}` (IFEval constraint spec), `code:{json}` (unit tests) or
    `toolcall:{json}` (the expected next action), as read by `rl/nemo_rl/anchored_rlvr/plugin/scoring.py`.
  - `summary.json`: `total`, `by_source`, `by_domain`, `dropped` (`<domain>:duplicate` / `<domain>:eval_overlap`) and
    `available` (rows per source, file or task that passed the loader's filters, before sampling).

## Semantics

1. Sources load in config order; each samples deterministically with `random.Random(f"{seed}:{key}")`.
2. Deduplication: SHA-1 of the lower-cased word sequence of the last user turn (tool-use rows: the conversation).
3. Decontamination: a prompt is dropped when it shares a 13-word n-gram with an eval item (n-grams found in 3+ eval
   items are templates and ignored) or equals a short eval item. Eval items: GSM8K test, MATH-500, GPQA-Diamond
   (Guru's offline copy), IFEval, LiveCodeBench v5/v6 (`lcb_revision`) and every 60+ character string of the files
   matching `decontamination.bench_files`. Instruction-following prompts are checked without their constraint
   sentences.
4. One final shuffle with `random.Random(seed)`: the same config and seed give the same ids in the same order.

## Sources

| Loader | Dataset | Reference | Main keys |
|---|---|---|---|
| `nv_math` | Nemotron-RL-math-OpenMathReasoning (`omr`), AceReason-Math (`acereason`) | boxed answer | `files.<name>.{count, max_answer_chars, max_chars, revision}` |
| `nv_mcqa` | Nemotron-RL-knowledge-mcqa | option letter | `count, pass_rate, max_chars` |
| `nv_if` | Nemotron-RL-instruction_following | `ifeval:` | `count, max_constraints` |
| `nv_rgym` | Nemotron-RL-ReasoningGym-v1 | short answer | `count, per_task, max_answer_chars, exclude_tasks` |
| `nv_code` | Nemotron-RL-coding-competitive_coding | `code:` stdio tests | `count, min_tests, max_chars` |
| `toolpivot` | Nemotron-RL-Agentic Conversational Tool-Use / Function-Calling Pivot | `toolcall:` | `files.{conv,fc}.{count, per_group, call_share, pass_rate, max_chars}` |
| `toolpivot_grounded` | as `toolpivot`, expected call arguments grounded in the conversation | `toolcall:` | `oversample`, `files` as above |
| `nemotron_agentic` | Nemotron-Agentic-v1 `interactive_agent` | `toolcall:` | `count, call_share, steps_per_dialog, tau2_tools_file` |
| `when2call` | When2Call (preference split) | `toolcall:` | `count, call_share` |
| `gsm8k` | GSM8K train | boxed answer | `count` |
| `guru` | IFM/guru-RL-92k | answer / `code:` | `files.<file>.{count, max_pass_rate, min_pass_rate, answer_types, gold_check}` |
| `webinstruct` | WebInstruct-verified | answer | `per_category, exclude_answer_types` |
| `ifmulti` | IF_multi_constraints_upto5 | `ifeval:` | `count, max_constraints, exclude_prior, focus_ids, focus_share` |
| `areal_tau2` | AReaL-tau2-data (SFT split) | `toolcall:` | `count, steps_per_dialog, tools_file` |

Every loader takes `revision` (pin it). Tool-use loaders drop rows offering two or more tool names of the held-out
agent benchmarks, and `toolpivot` also drops look-alike policy domains. Check each dataset's licence for your use.

## Run It

```bash
uv run nemotron steps run data_prep/prompt_pool                  # small public blend
PROMPT_POOL_TAU2_TOOLS=... PROMPT_POOL_TAU2_TASKS='...' PROMPT_POOL_AGENT_BENCH_TASKS='...' \
  uv run nemotron steps run data_prep/prompt_pool -c nemotron_rl_blend  # full Nemotron RL blend
```

`guru` with `gold_check` and the code scorer run untrusted programs (see `plugin/codeexec.py`): run inside a
disposable container.

## Repository Layout

- Manifest: `src/nemotron/steps/data_prep/prompt_pool/step.toml`
- Entry point: `src/nemotron/steps/data_prep/prompt_pool/step.py`
- Logic: `pool.py` (registry, decontamination, build), `sources.py`, `nv_sources.py`, `common.py`
- Configs: `config/default.yaml`, `config/nemotron_rl_blend.yaml`
