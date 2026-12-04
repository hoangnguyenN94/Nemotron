# eval/mr_bfcl

BFCL v4 Vietnamese **overall** against a hosted OpenAI-compatible endpoint.

Harness: EvalScope `bfcl_v4` (dataset
[tuandunghcmut/BFCL_v4_information](https://huggingface.co/datasets/tuandunghcmut/BFCL_v4_information)).
The headline `overall_acc` is the EvalScope `OVERALL` row. This step does not
recompute it. `live_relevance` is requested and reported; official OVERALL
excludes it.

Sheet default (free column): thinking on, `T=1.0`, `top_p=0.95`,
`max_tokens=8192`, batch 8, timeout 600. Forced column prefills
`Đây là quá trình suy nghĩ để giải quyết vấn đề:` (not the W1.1 MGSM opener).

English BFCL pack authoring stays on `byob/bfcl`. Single-turn W1.1 benches stay
on [`eval/mr_bench`](../mr_bench/README.md).

## Setup

1. Host the checkpoint (vLLM / NIM) with native tool calling and thinking
   enabled. Direct mode never starts the server.
2. Live runs need `evalscope[bfcl]`, `soundfile`, `bfcl-eval==2026.3.23`,
   and `pyarrow<26`.
3. `web_search_base` / `web_search_no_snippet` run only when `SERPAPI_API_KEY`
   is set. Other scoring splits always run.
4. Smoke with `tiny.yaml` (dry-run, one subset, no EvalScope). Never treat
   tiny as a quality number.

## Run

```bash
uv run nemotron steps run eval/mr_bfcl -c tiny --dry-run

export EVAL_ENDPOINT_URL=https://<host>/v1
export EVAL_MODEL_HANDLE=<served-model-name>
export NVIDIA_API_KEY=<token>

# Sheet free column (overall_acc)
uv run nemotron steps run eval/mr_bfcl -c bfcl_vi --batch <profile> \
  output_dir=$EVAL_RESULTS_DIR/bfcl_vi

# Sheet forced column
uv run nemotron steps run eval/mr_bfcl -c bfcl_vi mode=forced
```

Outputs under `output_dir`: `task.json`, `metrics.json`, and on a live run
`evalscope_report.json`. Read `overall_acc`.
