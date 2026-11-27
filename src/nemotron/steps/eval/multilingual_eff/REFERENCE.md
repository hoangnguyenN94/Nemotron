# Reference Numbers: Released Models

Baselines from this suite on released checkpoints (November 2026), thinking OFF and ON. Use them to check a
reproduction of the setup and as the "before" for a trained checkpoint. Nemotron 3.5 Lightning 30B-A3B is the target
model; the others are reference points.

Each cell is **accuracy % (mean output tokens per item)**. Exceptions:

- **m-ArenaHard:** the thinking-OFF answer's win rate against the same model's thinking-ON answer (50 = no quality
  loss). The ON cell is the reference.
- **τ-bench 2.0 / SEATau:** pass^1 over all simulations, and agent completion tokens per task.

| Language | Benchmark | Lightning-30B Off | Lightning-30B On | Nano-4B Off | Nano-4B On | Qwen3.5-4B Off | Qwen3.5-4B On | Gemma-4-E4B Off | Gemma-4-E4B On |
|---|---|---|---|---|---|---|---|---|---|
| en | MGSM | 97.6 (206) | 98.8 (942) | 90.0 (135) | 97.2 (308) | 96.0 (383) | 99.6 (2,278) | 96.0 (305) | 96.4 (645) |
| en | GSM8K | 93.8 (194) | 96.5 (1,261) | 86.6 (146) | 94.0 (326) | 94.9 (429) | 96.4 (2,348) | 93.6 (325) | 93.6 (648) |
| en | PolyMath | 31.9 (9,482) | 40.4 (16,578) | 7.6 (116) | 37.2 (3,501) | 40.7 (6,002) | 28.6* (21,825) | 11.6* (2,339) | 33.1 (4,220) |
| en | MMLU-ProX | 76.0 (2,090) | 78.9 (5,302) | 33.0 (6) | 65.8 (3,880) | 76.2 (2,018) | 76.7 (9,548) | 69.0 (1,115) | 70.1 (1,970) |
| en | m-ArenaHard (win % vs ON) | 20.1 (1,262) | ref (4,206) | 41.6 (1,079) | ref (2,486) | 38.8 (1,758) | ref (3,680) | 49.0 (1,476) | ref (2,145) |
| en | τ-bench 2.0 | 13.3 (1,737) | 50.7 (7,574) | 14.0 (2,229) | 31.3 (6,132) | 67.3 (2,943) | 57.3† (4,395) | 22.7† (846) | 35.3 (5,155) |
| vi | MGSM | 81.2 (300) | 91.2 (1,994) | 42.4 (110) | 73.2 (604) | 86.4 (482) | 90.0 (3,410) | 85.2 (433) | 90.0 (878) |
| vi | PolyMath | 31.8 (6,551) | 41.1 (16,685) | 4.5 (493) | 33.3 (3,183) | 36.4 (6,165) | 45.3 (12,950) | 25.2 (2,170) | 35.9 (4,190) |
| vi | MMLU-ProX | 62.2 (2,088) | 74.3 (5,690) | 23.1 (15) | 55.4 (2,322) | 67.7 (1,806) | 75.7 (5,747) | 65.6 (1,180) | 65.8 (1,993) |
| vi | VMLU | 52.2 (3) | 74.2 (1,487) | 41.0 (1) | 55.2 (362) | 63.2 (1) | 80.5 (2,125) | 64.1 (1) | 73.9 (331) |
| vi | m-ArenaHard (win % vs ON) | 47.5 (1,492) | ref (3,995) | 25.1 (1,547) | ref (2,768) | 30.4 (1,865) | ref (4,029) | 41.5 (1,674) | ref (2,434) |
| vi | SEATau | 8.3 (2,181) | 46.0 (9,515) | 12.2 (2,311) | 20.7 (7,147) | 61.0 (3,019) | 39.9† (4,410) | 14.0† (1,207) | 26.4 (6,265) |
| hi | GSM8K | 49.4 (4,517) | 87.8 (2,253) | 36.7 (1,379) | 65.8 (900) | 47.2 (400) | 82.9 (5,427) | 83.6 (440) | 84.3 (881) |
| hi | PluraMath | 23.5 (14,055) | 40.0 (16,741) | 4.7 (298) | 24.9 (2,886) | 26.2 (5,985) | 41.7 (11,979) | 25.2 (1,883) | 30.0 (3,929) |
| hi | MMLU-ProX | 59.0 (4,755) | 74.8 (5,857) | 27.2 (494) | 46.6 (3,843) | 51.9 (1,891) | 64.1 (5,931) | 62.1 (1,090) | 66.8 (1,965) |
| hi | MILU | 43.1 (4,405) | 83.4 (2,458) | 34.7 (470) | 46.5 (2,300) | 54.2 (1,253) | 69.5 (4,581) | 73.9 (560) | 75.3 (1,035) |
| hi | m-ArenaHard (win % vs ON) | 16.1 (5,463) | ref (3,935) | 38.1 (2,388) | ref (7,590) | 20.4 (1,905) | ref (4,000) | 43.8 (1,486) | ref (2,235) |
| hi | τ-bench 2.0 | 8.7 (2,484) | 32.0 (10,098) | 8.7 (1,886) | 20.7 (9,243) | 48.0 (3,800) | 41.3† (4,371) | 16.0 (1,285) | 19.3 (5,496) |

\* Not a real score. Qwen thinking ON is cut off at 32k tokens, and Gemma-E4B thinking-OFF answers cannot be parsed.

† At least 10% of simulations ended in serving or tool-call errors, which count as failed. Without those simulations,
the scores are: Qwen ON en 67.2, hi 50.4, SEATau 75.0; Gemma OFF en 25.4, SEATau 23.2.

## Setup Behind These Numbers

| Model | `target.tokenizer` @ revision | Sampling (`generation`) |
|---|---|---|
| Lightning-30B | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` @ `a9904d24` | temperature 1.0, top_p 0.95 |
| Nano-4B | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de` | temperature 1.0, top_p 0.95 |
| Qwen3.5-4B | `Qwen/Qwen3.5-4B` @ `851bf6e8` | temperature 1.0, top_p 0.95, top_k 20, presence_penalty 1.5 |
| Gemma-4-E4B | `google/gemma-4-E4B-it` @ `ee0ef602` | temperature 1.0, top_p 0.95, top_k 64 |

Every model used the following:

- **Serving:** vLLM, BF16.
- **Generation:** `max_gen_toks` 32768, one sample per item.
- **m-ArenaHard judge:** `nvidia/deepseek-ai/deepseek-v4.1-flash-1017`, run in both orders.
- **Agent tasks:** gpt-oss-120b is the user simulator and judge. τ-bench 2.0 has 150 tasks per language (airline,
  retail and telecom, 50 each). SEATau-vi has 556 simulations across `l2_interaction` and `l2_domain`.
- **Item counts:**
  - MGSM: 250
  - GSM8K: 1,319
  - PolyMath / PluraMath: 500, reported as the 1/2/4/8-weighted mean of the four levels
  - MMLU-ProX-Lite: 588
  - VMLU validation: 744
  - MILU-hi: 14,831 (the full test split)
  - m-ArenaHard: 500 prompts per language
