# Anchored RLVR (NeMo-RL): learning how long to think

Hybrid reasoning models answer with thinking ON or OFF. Thinking is more accurate, but it costs several times the
tokens on every prompt. This step trains the thinking mode to spend only what a prompt needs. The length reward of a
correct thinking response is anchored on the model's **own non-thinking answer** to the same prompt:

```
r(x, y) = c(y) + g(x) · c(y) · min(1, L_off(x) / L(y))
```

- `c`: correctness.
- `L`: response length.
- `L_off(x)`: the mean length of the model's non-thinking answers to `x`.
- `g(x)`: their solve rate.

Each reward is normalised within its rollout group (GDPO), the speed term is weighted per prompt by `g(x)`, and the
sum is z-scored over the batch. So prompts the non-thinking mode cannot solve train on correctness alone. The rest
learn to think no longer than the quick answer.

It runs on an **unmodified NeMo-RL v0.8.0** (`nvcr.io/nvidia/nemo-rl:v0.8.0`): GRPO loop, vLLM rollouts, Automodel
LoRA, k3 KL to the base model and multi-turn rollouts are all NeMo-RL's own.

## Flow

1. `data_prep/self_harvest`: the model's own ON (2×) and OFF (4×) samples per prompt are turned into rows
   `{messages, label, domain, L_off, g, trace}`. This step also repeats hard prompts (`g < 0.5`) up to 30% of the rows.
2. `rl/nemo_rl/anchored_rlvr` with `config/n35_stage2.yaml` runs Stage 2 (thinking ON, gated length reward), 300
   steps, 2 × 8 H100.
3. `eval/model_eval` evaluates the checkpoints (`step_*/policy/weights`, a PEFT adapter).

## What the step adds to NeMo-RL (`plugin/`)

| File | NeMo-RL extension point |
|---|---|
| `processor.py` | `register_processor("anchored_rlvr")`: renders the prompt with thinking ON / OFF per stage and passes `L_off`, `g` to the environment and estimator |
| `env.py` | `AnchoredRewardEnv` (Ray actor, `register_env`): scores the reply with the vendored scorer. Stage 2 uses NeMo-RL's two-turn rollout: generation stops at the think close or end of turn, and at the 6,144-token thinking cap the environment forces the close, then the reply follows |
| `advantage.py` | `GatedGDPOEstimator` (Stage 2): `z_batch(Â_c + g · Â_speed)`. `SelfDistillEstimator` (Stage 1): GDPO on `c` plus a dense teacher term from the reference policy |
| `scoring.py` | The vendored answer checker: math, MCQ, IFEval, code, tool calls |
| `runner.py` | `setup()` + `grpo_train()` as `examples/run_grpo.py`. Swaps in the estimator and clears `sample_mask` for zero-advantage rollouts. Refuses any config that would silently change the recipe |

NeMo-RL validates `grpo.adv_estimator.name` against its own estimators and has no estimator registry. The config
therefore names the closest native one (`gdpo` for Stage 2, `grpo` for Stage 1), and the runner replaces it.

## Configs

- `nemo_rl_grpo_base_v0.8.0.yaml`: NeMo-RL's `examples/configs/grpo_math_1B.yaml` at `v0.8.0`, unchanged.
- `base.yaml`: the recipe's settings on top of it:
  - 16 × 8 rollouts, two optimizer steps per batch
  - AdamW lr 2e-5 / wd 0 / betas (0.9, 0.99), constant schedule
  - clip [0.2, 0.28], TIS 2
  - k3 KL 0.01 with the log-ratio clamped to ±10
  - LoRA r 64 / α 128
  - temperature 1.0, top-p 1.0
- `n35_stage2.yaml`: NVIDIA Nemotron 3.5 Lightning 30B-A3B, Stage 2 from the base model. The backend settings are
  taken from NeMo-RL's own Lightning recipe (`dapo-nanov3.5-30BA3B-4n8g-automodel-ep8.yaml`): EP 8, TE linears,
  grouped-GEMM experts. LoRA goes on `q_proj, k_proj, v_proj, o_proj, in_proj`, the reference trainer's targets.

## Run

```bash
ANCHORED_MODEL_PATH=/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
ANCHORED_TRAIN_JSONL=/data/self_harvest/n35/stage2.jsonl ANCHORED_OUTPUT_DIR=/results/n35_stage2 \
  uv run nemotron steps run rl/nemo_rl/anchored_rlvr -c n35_stage2
```

The Nemotron and Qwen overlays use MTP speculative decoding, which loads the drafter from a local checkpoint
directory: set `ANCHORED_MODEL_PATH` to a local snapshot of the model (the default is the Hugging Face repo id).

Set `ANCHORED_PREPARE_NODES=1` on multi-node Ray clusters so every node installs the scorer's IFEval packages. Per
step, `logs/*/metrics.jsonl` holds NeMo-RL's train metrics plus `anchored/acc`, `anchored/gen_tokens`,
`anchored/closed` (thinking closed on its own), `anchored/forced` and `anchored/live_share`.

## Deviations from the reference trainer

- **Stage 2 after Stage 1.** NeMo-RL's LoRA warm start (`lora_cfg.restore_from`) snapshots the KL reference *after*
  loading the adapter, so the reference would include the Stage-1 adapter. The recipe's reference is the base model:
  with `anchored.init_adapter` set for Stage 2, the runner zeroes the LoRA `B` matrices of every worker's reference
  copy after setup (a LoRA layer with `B = 0` is the base layer), so the policy starts from the Stage-1 adapter and the
  KL anchors to the base. Automodel backend only (Megatron is refused).

## Tests

`tests/steps/rl/nemo_rl/anchored_rlvr/`:
- the estimators match the reference implementation to 1e-5 on synthetic groups
- the vendored scorer equals the reference scorer
- reward edge cases: no close, forced close, end of turn inside the thinking
- `data_prep/self_harvest` row selection equals the reference trainer's
- the configs keep the recipe over NeMo-RL's defaults, and the runner hooks work

The parity tests compare against the reference implementation, which is not part of this repository: they run only
when `ANCHORED_REFERENCE_SRC` points at its `src` directory and skip otherwise.
