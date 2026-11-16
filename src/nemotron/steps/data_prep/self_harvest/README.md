# Self-Harvest Prep

Use `data_prep/self_harvest` to build the prompt rows of `rl/nemo_rl/anchored_rlvr` from the policy model's own
samples: a thinking-ON harvest (labels and correct traces) and a thinking-OFF harvest of the same prompts (the
non-thinking length `L_off` and solve rate `g` of each prompt).

## Inputs And Outputs

- Consume an ON harvest and an OFF harvest in the reference format: one JSON record per prompt with `id`, `domain`,
  `messages`, `reference`, `label` {source, value, span, keep} and `samples` [{trace, post, finished}]; a jsonl file
  or a run dir of `shards/shard_*.jsonl`.
- Produce `stage1.jsonl`, `stage2.jsonl` and `summary.json` under `output_dir`.

## Semantics (`mode: import`)

Identical to the reference trainer's row selection (`harvest.py` docstring has the details):

- train-split rows (id hash) with a verified or majority label; the shortest label-matching finished sample's
  trace; 6,000 / 32,000 / 6,000-character prompt / trace / reply limits;
- `L_off = 1 + mean(tokens(trace + post) + 1)` over finished OFF samples (rows without one are dropped);
- `g` = OFF solve rate, unfinished samples wrong, 1 for prompts without OFF samples;
- Stage 2: rows with `g < 0.5` repeated `round(0.3 / 0.7 · (N − H) / H)` times in all;
- one shuffle with `random.Random(seed)` (seed 0).

## Generate mode

`mode: generate` samples the model on a prompt jsonl (`data_prep/prompt_pool` output) with offline vLLM and writes
`harvest/on` and `harvest/off` run dirs (`settings.json` + `shards/shard_XX.jsonl`), then imports them. Per prompt,
labels follow the reference harvester (`labels.py`):

- answer rows: the final answer of every finished sample is extracted; `verified` when some sample matches the
  reference (keep = the matching samples, label = the first one's own answer); `majority` when there is no reference
  and at least `label.min_agreement` (0.75) of the finished samples agree; a reference that no sample matches gives
  `majority_ref_mismatch` or no label, both dropped by import;
- `ifeval:` / `toolcall:` / `code:` rows: `verified` when some finished sample passes the row's scorer (IFEval
  prompt-level strict, next-action match, unit tests).

`generate.num_shards` / `generate.shard` split the prompts by id hash over parallel jobs; each job appends to its own
shard file and skips ids already there (resume). With more than one shard, run `mode: import` with
`harvest=<output_dir>/harvest/on off_harvest=<output_dir>/harvest/off` once every shard has finished. A run dir
refuses a shard harvested with different settings.

Use `import` on existing harvests to reproduce the reference row selection.

## Run It

```bash
uv run nemotron steps run data_prep/self_harvest -c n35 harvest=<ON harvest> off_harvest=<OFF harvest>
```

The scorer needs `math-verify`, and for instruction-following rows `lm-eval==0.4.8`, `langdetect`,
`immutabledict` and `nltk` (see `rl/nemo_rl/anchored_rlvr/plugin/scoring.py`).

## Repository Layout

- Manifest: `src/nemotron/steps/data_prep/self_harvest/step.toml`
- Entry point: `src/nemotron/steps/data_prep/self_harvest/step.py`
- Logic: `src/nemotron/steps/data_prep/self_harvest/harvest.py`
- Configs: `config/default.yaml`, `config/{n35,qwen36,gemma4}.yaml`, `config/tiny.yaml`
